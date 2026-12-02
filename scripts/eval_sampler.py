"""Compare sampler presets (greedy vs DRY ...) for one quant: results/sampler_compare.csv
and outputs/compare_sampler/<stem>.png (input | greedy | <preset> ...).

Reads outputs/<quant>/<stem>/ (greedy) and outputs/<quant>+<preset>/<stem>/.

Usage:
    uv run python scripts/eval_sampler.py --quant Q5_K_M --presets dry16 dry32
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from evaluate import ROOT, content_box, load_render, ssim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", default="Q5_K_M")
    ap.add_argument("--presets", nargs="+", default=["dry16", "dry32"])
    args = ap.parse_args()
    variants = [("greedy", ROOT / "outputs" / args.quant)] + [(p, ROOT / "outputs" / f"{args.quant}+{p}") for p in args.presets]
    stems = sorted({m.parent.name for _, d in variants[1:] for m in d.glob("*/meta.json") if "__" not in m.parent.name})
    rows = []
    font = ImageFont.load_default(size=18)
    for stem in stems:
        src = next((ROOT / "test_images").glob(f"{stem}.*"))
        box = content_box(src)
        inp = Image.open(ROOT / "outputs/_inputs" / f"{stem}.png").convert("RGB").crop(box)
        cells = [("input", inp)]
        for name, d in variants:
            mp = d / stem / "meta.json"
            if not mp.exists():
                continue
            m = json.loads(mp.read_text())
            r = load_render(d / stem / "render.png", box) if m.get("rendered") else None
            valid = bool(m.get("parsed") and m.get("rendered"))
            rows.append({"image": stem, "sampler": name, "stop_reason": m["stop_reason"], "valid": valid,
                         "output_tokens": m["output_tokens"], "tok_per_s": m["tok_per_s"], "total_s": m["total_s"],
                         "peak_footprint_gb": m["peak_footprint_gb"], "ssim_vs_input": ssim(r, inp)})
            cells.append((f"{name} ({m['output_tokens']} tok, {m['stop_reason']})", r))
        W = 360
        H = round(W * inp.height / inp.width)
        sheet = Image.new("RGB", (W * len(cells), H + 28), "white")
        dr = ImageDraw.Draw(sheet)
        for i, (label, im) in enumerate(cells):
            if im is not None:
                sheet.paste(im.resize((W, H), Image.LANCZOS), (i * W, 28))
            else:
                dr.rectangle((i * W, 28, (i + 1) * W - 1, H + 27), fill=(235, 235, 235))
                dr.text((i * W + 10, 28 + H // 2), "no SVG", fill=(200, 0, 0), font=font)
            dr.text((i * W + 6, 4), label, fill=(0, 0, 0), font=font)
        out = ROOT / "outputs/compare_sampler" / f"{stem}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out)
    with (ROOT / "results/sampler_compare.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for grp, pred in (("drawn", lambda s: s.startswith("syn_")), ("photo_illust", lambda s: not s.startswith("syn_"))):
        for name, _ in variants:
            rs = [r for r in rows if r["sampler"] == name and pred(r["image"])]
            if not rs:
                continue
            ok = [r for r in rs if r["valid"]]
            ss = [r["ssim_vs_input"] for r in ok if r["ssim_vs_input"] is not None]
            print(f"{grp:12} {name:7} valid {len(ok)}/{len(rs)}  loops {sum(r['stop_reason'].startswith('loop') for r in rs)}  "
                  f"mean_s(valid) {sum(r['total_s'] for r in ok) / max(1, len(ok)):6.1f}  "
                  f"mean_tok/s {sum(r['tok_per_s'] or 0 for r in rs) / len(rs):5.1f}  "
                  f"ssim {sum(ss) / max(1, len(ss)):.3f}")


if __name__ == "__main__":
    main()
