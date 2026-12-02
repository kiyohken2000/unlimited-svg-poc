"""Produce baseline SVGs with the official Hugging Face Space (HANDOFF step 2).

Calls the baidu/Unlimited-SVG Space (ZeroGPU) over the same wire the Space's
own UI uses:

  POST /upload                          raw image bytes -> server-side path
  POST /gradio_api/call/v2/generate     {image_path, temperature, max_tokens, partial_svg}
  GET  /gradio_api/call/v2/generate/ID  SSE stream of {"add": ...} / {"done": ...}

One ZeroGPU call ("take") is capped at ~120 s, so long SVGs are produced in
several takes: each continuation re-sends the partial SVG as the open
assistant turn. This mirrors the Space UI. Note that a chained greedy output
is not guaranteed to equal a single-pass greedy output (the partial is
re-tokenised and re-prefilled), and the model sometimes restarts the SVG from
scratch on a continuation; both are recorded in meta.json.

Your Hugging Face token (from `hf auth login`) is sent so the GPU time is
charged to your account's ZeroGPU quota.

Usage:
    uv run python scripts/baseline_spaces.py test_images/syn_shapes_basic.png [more ...]
        [--temperature 0] [--max-tokens 30000] [--max-takes 6] [--force]
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree

import httpx
from huggingface_hub import HfApi, get_token, hf_hub_download
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import official, space_jpeg_roundtrip  # noqa: E402

SPACE_ID = "baidu/Unlimited-SVG"
BASE = "https://baidu-unlimited-svg.hf.space"
ROOT = Path(__file__).resolve().parent.parent
SVG_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)
MODEL_ID = "baidu/Unlimited-SVG"
MODEL_REVISION = "b639846504cd82058351bd2db65da17c4a848b6c"
_TOKENIZER: Tokenizer | None = None


def count_tokens(text: str) -> int:
    """Real model tokens. The Space's own "tokens" field counts streamer chunks
    (several tokens each), so it cannot be used for budgets or speed."""
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = Tokenizer.from_file(hf_hub_download(MODEL_ID, "tokenizer.json", revision=MODEL_REVISION))
    return len(_TOKENIZER.encode(text, add_special_tokens=False).ids)


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def upload(client: httpx.Client, png_bytes: bytes) -> str:
    r = client.post(f"{BASE}/upload", content=png_bytes, timeout=120)
    r.raise_for_status()
    return r.json()["path"]


def take(client: httpx.Client, image_path: str, temperature: float, max_tokens: int, partial: str) -> dict:
    """Run one ZeroGPU take. Returns {"text", "done", "error", "tokens", "elapsed", ...}."""
    args = {"image_path": image_path, "temperature": temperature,
            "max_tokens": max_tokens, "partial_svg": partial}
    r = client.post(f"{BASE}/gradio_api/call/v2/generate", json=args, timeout=120)
    r.raise_for_status()
    event_id = r.json()["event_id"]

    out = {"text": "", "done": None, "error": None, "tokens": 0, "first_token_s": None}
    t0 = time.perf_counter()
    event = None
    with client.stream("GET", f"{BASE}/gradio_api/call/v2/generate/{event_id}", timeout=httpx.Timeout(60, read=600)) as s:
        for line in s.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
                continue
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if event == "heartbeat" or not data or data == "null":
                continue
            try:
                arr = json.loads(data)
                payload = json.loads(arr[0] if isinstance(arr, list) else arr)
            except (json.JSONDecodeError, TypeError, IndexError):
                if event == "error":
                    out["error"] = data[:2000]
                    break
                continue
            if "add" in payload:
                if out["first_token_s"] is None:
                    out["first_token_s"] = round(time.perf_counter() - t0, 2)
                out["text"] += payload["add"]
                out["tokens"] = payload.get("tokens", out["tokens"])
            elif payload.get("done"):
                out["done"] = payload
            elif "error" in payload:
                out["error"] = payload["error"]
            if event in ("complete", "error"):
                break
    out["elapsed"] = round(time.perf_counter() - t0, 2)
    return out


def render(svg_path: Path, png_path: Path) -> bool:
    try:
        subprocess.run(["resvg", "-w", "2048", "-h", "2048", str(svg_path), str(png_path)],
                       check=True, capture_output=True, timeout=120)
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as exc:
        log(f"  render failed: {exc}")
        return False


def run_image(client: httpx.Client, src: Path, args, space_sha: str) -> None:
    out_dir = ROOT / "baseline" / src.stem
    if (out_dir / "meta.json").exists() and not args.force:
        log(f"skip {src.name} (already has baseline; --force to redo)")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    prepared = official(src)
    prepared.save(out_dir / "input_2048.png")                      # what we upload
    space_jpeg_roundtrip(prepared).save(out_dir / "input_space_jpeg.png")  # what the model sees
    buf = io.BytesIO()
    prepared.save(buf, "PNG")
    server_path = upload(client, buf.getvalue())
    log(f"{src.name}: uploaded")

    raw, takes, restarts = "", [], 0
    finished, stop_reason = False, None
    for i in range(args.max_takes):
        cont = bool(raw)
        log(f"  take {i + 1} ({'continue from ' + str(len(raw)) + ' chars' if cont else 'fresh'})")
        t = take(client, server_path, args.temperature, args.max_tokens, raw)
        info = {k: t[k] for k in ("elapsed", "first_token_s", "error")}
        info["chunks"] = t["tokens"]
        info["tokens"] = count_tokens(t["text"])
        info["tok_per_s"] = round(info["tokens"] / t["elapsed"], 1) if t["elapsed"] else None
        info["done"] = t["done"]
        info["continuation"] = cont
        # Space UI rule: a "<svg" in a continuation's first bytes = restart from scratch
        restarted = cont and "<svg" in t["text"][:400]
        info["restarted"] = restarted
        takes.append(info)
        log(f"  take {i + 1}: {info['tokens']} tok in {t['elapsed']}s ({info['tok_per_s']} tok/s)"
            f"{' RESTART' if restarted else ''}{' ERROR ' + str(t['error'])[:200] if t['error'] else ''}")
        if t["error"] and not t["text"]:
            stop_reason = "error"
            break
        if restarted:
            restarts += 1
            raw = t["text"]
            if restarts >= args.max_restarts:
                stop_reason = "too_many_restarts"
                break
        else:
            raw += t["text"]
        if "</svg>" in raw:
            finished, stop_reason = True, "svg_closed"
            break
        done = t["done"] or {}
        # Re-encoding the streamed text can give a few % fewer tokens than were
        # generated, so treat >= 90% of the take budget as "budget hit, continue".
        if done and info["tokens"] < 0.9 * done.get("limit", 0):
            stop_reason = "eos_without_close"   # ended before the take's budget but no </svg>
            break
        if t["error"]:
            stop_reason = "error"
            break
    else:
        stop_reason = "max_takes"

    (out_dir / "raw.txt").write_text(raw, encoding="utf-8")
    m = SVG_RE.search(raw)
    parsed = rendered = False
    if m:
        svg = m.group()
        (out_dir / "output.svg").write_text(svg, encoding="utf-8")
        try:
            ElementTree.fromstring(svg)
            parsed = True
        except ElementTree.ParseError as exc:
            log(f"  parse error: {exc}")
        rendered = render(out_dir / "output.svg", out_dir / "render.png")

    meta = {
        "image": src.name,
        "space": SPACE_ID,
        "space_sha": space_sha,
        "model_revision_note": "Space loads baidu/Unlimited-SVG main (bf16, eager attn, torch 2.8.0, transformers 4.46.3)",
        "prompt": "<image> SVG:",
        "temperature": args.temperature,
        "max_tokens_per_take_requested": args.max_tokens,
        "preprocess": "official (exif_transpose, flatten_alpha, pad 2048 bicubic gray127) + server JPEG q95",
        "finished": finished,
        "stop_reason": stop_reason,
        "svg_found": bool(m),
        "parsed": parsed,
        "rendered": rendered,
        "total_tokens": count_tokens(raw),
        "tokens_generated_all_takes": sum(t["tokens"] for t in takes),
        "final_chars": len(raw),
        "restarts": restarts,
        "takes": takes,
        "gpu_seconds_approx": round(sum(t["elapsed"] for t in takes), 1),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"  => finished={finished} stop={stop_reason} parsed={parsed} rendered={rendered} "
        f"tokens={meta['total_tokens']} takes={len(takes)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=30000, help="per-take request; the Space caps by its GPU window")
    ap.add_argument("--max-takes", type=int, default=6)
    ap.add_argument("--max-restarts", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    token = get_token()
    if not token:
        sys.exit("No Hugging Face token: run `hf auth login` first.")
    space_sha = HfApi().space_info(SPACE_ID).sha
    with httpx.Client(headers={"Authorization": f"Bearer {token}"}) as client:
        for img in args.images:
            try:
                run_image(client, img, args, space_sha)
            except httpx.HTTPError as exc:
                log(f"{img.name}: HTTP error {exc!r}")


if __name__ == "__main__":
    main()
