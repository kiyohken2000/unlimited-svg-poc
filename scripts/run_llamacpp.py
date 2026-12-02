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

ROOT = Path(__file__).resolve().parent.parent
LLAMA = ROOT / "llama.cpp"
CLI = LLAMA / "build/bin/llama-mtmd-cli"
GGUF = ROOT / "models/gguf"
MMPROJ = GGUF / "mmproj-Unlimited-SVG-F16.gguf"
SVG_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)
TS_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")  # m.ss.mmm.uuu prefix of llama log lines (time since start)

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


def run_one(quant: str, image: Path, args) -> dict:
    out_dir = ROOT / "outputs" / quant / image.stem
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
           "--flash-attn", "off", "-ngl", "99", "--log-timestamps"]
    print(f"[{datetime.now():%H:%M:%S}] run {quant}/{image.stem}", flush=True)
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
        "params": {"temp": 0, "n_predict": args.max_tokens, "ctx": 32768, "flash_attn": "off", "ngl": 99},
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quant", nargs="+", default=["F16", "Q8_0", "Q5_K_M", "Q4_K_M"])
    ap.add_argument("--images", nargs="+", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=30000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for q in args.quant:
        for img in args.images:
            run_one(q, img, args)


if __name__ == "__main__":
    main()
