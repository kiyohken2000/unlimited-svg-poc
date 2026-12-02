"""Run Unlimited-SVG with llama.cpp (llama-mtmd-cli, Metal) and record measurements.

For each (quant, image) it:
  * prepares the input exactly like the baseline (scripts/preprocess.py, incl. the
    Space's JPEG q95 round trip) into outputs/_inputs/<stem>.png
  * runs llama-mtmd-cli under /usr/bin/time -l (greedy, prompt " SVG:", -n 30000)
  * streams stdout; stops the run early when the output is in a degenerate loop
    (see LOOP RULES below) and records stop_reason="loop"
  * extracts the <svg>, parses it, renders it with resvg at 2048x2048
  * writes outputs/<quant>/<stem>/{raw.txt, output.svg, render.png, run.log, meta.json}

LOOP RULES (stop early, saves ~10 min per looping run; tokens before the stop are kept):
  exact:      the last >= 1500 chars are one block of <= 400 chars repeated >= 10 times
  normalized: with every digit replaced by '#', the last >= 6000 chars are periodic
              (catches loops with drifting numbers, e.g. "M0 3623V1630M0 3633V1620 ...")

Timing comes from the log timestamps (load, image encode) and from the stdout
stream (first token -> last token). Peak memory = "peak memory footprint" of
/usr/bin/time -l (includes Metal allocations); max RSS is recorded too.

Usage:
    uv run python scripts/run_llamacpp.py --quant F16 Q8_0 --images test_images/syn_*.png [--force]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import prepare  # noqa: E402
from svg_repair import repair  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LLAMA = ROOT / "llama.cpp"
CLI = LLAMA / "build/bin/llama-mtmd-cli"
GGUF = ROOT / "models/gguf"
MMPROJ = GGUF / "mmproj-Unlimited-SVG-F16.gguf"
SVG_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)
TS_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")  # m.ss.mmm.uuu prefix of llama log lines (time since start)

# Extra sampler arguments appended after the greedy defaults (see docs/DECISIONS.md D9).
# DRY with sequence breakers disabled: the loops repeat whole lines that contain '"' and
# newlines, which are DRY's default breakers, so the defaults never match them.
_DRY = ["--dry-base", "1.75", "--dry-penalty-last-n", "32768", "--dry-sequence-breaker", "none"]
SAMPLER_PRESETS: dict[str, list[str]] = {
    "greedy": [],
    "dry16": ["--dry-multiplier", "0.8", "--dry-allowed-length", "16", *_DRY],
    "dry32": ["--dry-multiplier", "0.8", "--dry-allowed-length", "32", *_DRY],
    "dry8": ["--dry-multiplier", "0.8", "--dry-allowed-length", "8", *_DRY],
    "rep105": ["--repeat-penalty", "1.05", "--repeat-last-n", "256"],
}

FALLBACK = "dry32"  # preset for the second attempt of --sampler auto

_TOK: Tokenizer | None = None


def count_tokens(text: str) -> int:
    global _TOK
    if _TOK is None:
        _TOK = Tokenizer.from_file(hf_hub_download(
            "baidu/Unlimited-SVG", "tokenizer.json", revision="b639846504cd82058351bd2db65da17c4a848b6c"))
    return len(_TOK.encode(text, add_special_tokens=False).ids)


def _periodic_tail(s: str, min_len: int, max_period: int, min_reps: int) -> int | None:
    if len(s) < min_len:
        return None
    for p in range(1, max_period + 1):
        block = s[-p:]
        reps = min_len // p + (1 if min_len % p else 0)
        if reps < min_reps:
            reps = min_reps
        if len(s) >= p * reps and s[-p * reps:] == block * reps:
            return p
    return None


def detect_loop(text: str) -> str | None:
    if _periodic_tail(text[-4000:], 1500, 400, 10):
        return "exact"
    norm = re.sub(r"\d", "#", text[-12000:])
    if _periodic_tail(norm, 6000, 600, 10):
        return "normalized"
    return None


def git_rev() -> str:
    try:
        return subprocess.run(["git", "-C", str(LLAMA), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except subprocess.CalledProcessError:
        return "unknown"


def parse_log(log: str) -> dict:
    def ts(line: str) -> float | None:
        m = TS_RE.match(line)
        if not m:
            return None
        mins, secs, ms, us = map(int, m.groups())
        return mins * 60 + secs + ms / 1e3 + us / 1e6

    out: dict = {}
    for line in log.splitlines():
        t = ts(line)
        if "main: loading model" in line and t is not None:
            out["t_loading_model"] = t
        elif "encoding mtmd batch" in line and t is not None and "t_encode_start" not in out:
            out["t_encode_start"] = t
        elif "batch encoding done in" in line:
            m = re.search(r"done in (\d+) ms", line)
            if m:
                out["image_encode_ms"] = int(m.group(1))
        m = re.search(r"^\s*(\d+)\s+peak memory footprint", line)
        if m:
            out["peak_footprint_bytes"] = int(m.group(1))
        m = re.search(r"^\s*(\d+)\s+maximum resident set size", line)
        if m:
            out["max_rss_bytes"] = int(m.group(1))
        m = re.search(r"^\s*([\d.]+) real", line)
        if m:
            out["wall_s"] = float(m.group(1))
    if "t_encode_start" in out:
        # everything before the image batch starts: process start, Metal init, weights load, warmup
        out["load_s"] = round(out["t_encode_start"], 2)
    return out


def render(svg: Path, png: Path) -> bool:
    try:
        subprocess.run(["resvg", "-w", "2048", "-h", "2048", str(svg), str(png)],
                       check=True, capture_output=True, timeout=180)
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False


def run_one(quant: str, image: Path, args, sampler: str | None = None, out_dir: Path | None = None) -> dict:
    sampler = sampler or args.sampler
    if sampler == "auto":
        return run_auto(quant, image, args)
    out_dir = out_dir or ROOT / "outputs" / (quant + (f"+{args.tag}" if args.tag else "")) / image.stem
    meta_path = out_dir / "meta.json"
    if meta_path.exists() and not args.force:
        print(f"skip {quant}/{image.stem}")
        return json.loads(meta_path.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)

    inp = ROOT / "outputs/_inputs" / f"{image.stem}.png"
    if not inp.exists():
        inp.parent.mkdir(parents=True, exist_ok=True)
        prepare(image, space_jpeg=True).save(inp)

    model = GGUF / f"Unlimited-SVG-{quant}.gguf"
    cmd = ["/usr/bin/time", "-l", str(CLI), "-m", str(model), "--mmproj", str(MMPROJ),
           "--image", str(inp), "-p", " SVG:", "--chat-template", "deepseek-ocr",
           "--temp", "0", "-n", str(args.max_tokens), "-c", "32768",
           "--flash-attn", "off", "-ngl", "99", "--log-timestamps"] + SAMPLER_PRESETS[sampler]
    print(f"[{datetime.now():%H:%M:%S}] run {quant}/{image.stem} ({sampler})", flush=True)
    t_start = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)

    err_chunks: list[bytes] = []
    th = threading.Thread(target=lambda: err_chunks.extend(iter(lambda: proc.stderr.read(4096), b"")), daemon=True)
    th.start()

    buf = bytearray()
    t_first = t_last = None
    stop_reason = None
    last_check = 0
    while True:
        chunk = proc.stdout.read(256)
        if not chunk:
            break
        now = time.perf_counter()
        if t_first is None:
            t_first = now
        t_last = now
        buf += chunk
        if len(buf) - last_check >= 400:
            last_check = len(buf)
            text = buf.decode("utf-8", errors="ignore")
            kind = detect_loop(text)
            if kind:
                stop_reason = f"loop_{kind}"
                # stop llama-mtmd-cli (the child of /usr/bin/time) so time still prints its stats
                kids = subprocess.run(["pgrep", "-P", str(proc.pid)], capture_output=True, text=True).stdout.split()
                for k in kids:
                    os.kill(int(k), signal.SIGINT)
                break
    proc.wait()
    th.join(timeout=10)
    t_end = time.perf_counter()

    raw = buf.decode("utf-8", errors="ignore")
    log = b"".join(err_chunks).decode("utf-8", errors="ignore")
    (out_dir / "raw.txt").write_text(raw, encoding="utf-8")
    (out_dir / "run.log").write_text(log, encoding="utf-8")

    tokens = count_tokens(raw)
    m = SVG_RE.search(raw)
    parsed = rendered = False
    n_elements = n_paths = None
    if m:
        svg = m.group()
        (out_dir / "output.svg").write_text(svg, encoding="utf-8")
        try:
            tree = ElementTree.fromstring(svg)
            parsed = True
            n_elements = sum(1 for _ in tree.iter()) - 1
            n_paths = sum(1 for e in tree.iter() if e.tag.endswith("path"))
        except ElementTree.ParseError:
            pass
        rendered = render(out_dir / "output.svg", out_dir / "render.png")
    if stop_reason is None:
        if m:
            stop_reason = "svg_closed"
        elif tokens >= args.max_tokens - 5:
            stop_reason = "max_tokens"
        else:
            stop_reason = f"exit_{proc.returncode}"

    lg = parse_log(log)
    gen_s = (t_last - t_first) if (t_first and t_last and t_last > t_first) else None
    meta = {
        "quant": quant,
        "image": image.name,
        "llama_cpp": git_rev(),
        "model": model.name,
        "mmproj": MMPROJ.name,
        "params": {"temp": 0, "n_predict": args.max_tokens, "ctx": 32768, "flash_attn": "off", "ngl": 99,
                   "sampler": sampler, "sampler_args": SAMPLER_PRESETS[sampler]},
        "stop_reason": stop_reason,
        "svg_found": bool(m),
        "parsed": parsed,
        "rendered": rendered,
        "n_elements": n_elements,
        "n_paths": n_paths,
        "output_tokens": tokens,
        "output_chars": len(raw),
        "load_s": lg.get("load_s"),
        "image_encode_s": round(lg["image_encode_ms"] / 1000, 2) if "image_encode_ms" in lg else None,
        "time_to_first_output_s": round(t_first - t_start, 2) if t_first else None,
        "generation_s": round(gen_s, 2) if gen_s else None,
        "tok_per_s": round(tokens / gen_s, 1) if gen_s else None,
        "total_s": round(t_end - t_start, 2),
        "peak_footprint_gb": round(lg["peak_footprint_bytes"] / 1e9, 3) if "peak_footprint_bytes" in lg else None,
        "max_rss_gb": round(lg["max_rss_bytes"] / 1e9, 3) if "max_rss_bytes" in lg else None,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"   -> {stop_reason} parsed={parsed} tokens={tokens} {meta['tok_per_s']} tok/s "
          f"total={meta['total_s']}s peak={meta['peak_footprint_gb']}GB", flush=True)
    return meta


def try_repair(attempt_dir: Path) -> dict | None:
    """Repair a closed-but-broken SVG. Accepted only if >= 90 % of the elements survive and the
    render is not blank (a dropped closing tag can move the whole drawing into <defs>)."""
    svg = attempt_dir / "output.svg"
    if not svg.exists():
        return None
    fixed, info = repair(svg.read_text(encoding="utf-8"))
    if info["kept_ratio"] < 0.9:
        return {**info, "accepted": False, "why": "too many elements lost"}
    (attempt_dir / "repaired.svg").write_text(fixed, encoding="utf-8")
    if not render(attempt_dir / "repaired.svg", attempt_dir / "repaired.png"):
        return {**info, "accepted": False, "why": "does not render"}
    import numpy as np
    from PIL import Image
    im = Image.open(attempt_dir / "repaired.png").convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    if float(np.asarray(bg.convert("L").resize((256, 256))).std()) < 2.0:
        return {**info, "accepted": False, "why": "blank render"}
    return {**info, "accepted": True}


def run_auto(quant: str, image: Path, args) -> dict:
    """Two-stage decoding: greedy first (best for drawn images, where DRY corrupts legitimately
    repeated attributes such as font-family); only when greedy loops or yields an SVG that does not
    parse/render, decode again with the FALLBACK DRY preset. Total time includes both attempts."""
    out_dir = ROOT / "outputs" / f"{quant}+auto" / image.stem
    meta_path = out_dir / "meta.json"
    if meta_path.exists() and not args.force:
        print(f"skip {quant}+auto/{image.stem}")
        return json.loads(meta_path.read_text())
    dirs = [out_dir / "1_greedy", out_dir / f"2_{FALLBACK}"]
    attempts = [run_one(quant, image, args, "greedy", dirs[0])]
    repairs: list = [None]
    files = ("output.svg", "render.png")

    def good(a, d, i):
        if a["parsed"] and a["rendered"]:
            return True
        if a["stop_reason"] == "svg_closed":  # finished but broken: try a repair before decoding again
            repairs[i] = try_repair(d)
            return bool(repairs[i] and repairs[i]["accepted"])
        return False

    ok = good(attempts[0], dirs[0], 0)
    if not ok:
        attempts.append(run_one(quant, image, args, FALLBACK, dirs[1]))
        repairs.append(None)
        ok = good(attempts[1], dirs[1], 1)
    i = len(attempts) - 1
    final = attempts[i]
    if repairs[i] and repairs[i]["accepted"]:
        files = ("repaired.svg", "repaired.png")
    for f, g in zip(files, ("output.svg", "render.png")):
        if (dirs[i] / f).exists():
            (out_dir / g).write_bytes((dirs[i] / f).read_bytes())
    meta = {**final, "parsed": ok or final["parsed"], "rendered": ok or final["rendered"],
            "repaired": bool(repairs[i] and repairs[i]["accepted"]), "repairs": repairs,
            "sampler": "auto", "used": final["params"].get("sampler", "greedy"), "n_attempts": len(attempts),
            "output_tokens_all": sum(a["output_tokens"] for a in attempts),
            "total_s": round(sum(a["total_s"] for a in attempts), 2),
            "peak_footprint_gb": max(a["peak_footprint_gb"] or 0 for a in attempts),
            "attempts": [{k: a[k] for k in ("stop_reason", "parsed", "rendered", "output_tokens", "total_s")} | {"sampler": a["params"].get("sampler", "greedy")}
                         for a in attempts]}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"   => auto: {len(attempts)} attempt(s), final {final["params"].get("sampler", "greedy")} valid={ok} "
          f"repaired={meta['repaired']} total={meta['total_s']}s", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quant", nargs="+", default=["F16", "Q8_0", "Q5_K_M", "Q4_K_M"])
    ap.add_argument("--images", nargs="+", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=30000)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--sampler", choices=[*SAMPLER_PRESETS, "auto"], default="greedy",
                    help="auto = greedy, then FALLBACK DRY preset only if greedy loops or breaks the XML")
    ap.add_argument("--tag", default="", help="output dir suffix: outputs/<quant>+<tag>/ (default: sampler name unless greedy)")
    args = ap.parse_args()
    if not args.tag and args.sampler not in ("greedy", "auto"):
        args.tag = args.sampler
    for q in args.quant:
        for img in args.images:
            run_one(q, img, args)


if __name__ == "__main__":
    main()
