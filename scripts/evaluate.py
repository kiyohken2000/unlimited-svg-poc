"""Score llama.cpp outputs against the baseline and the input image (HANDOFF step 5).

Reads outputs/<quant>/<stem>/meta.json (+ render.png) and baseline/<stem>/,
then writes:
  results/runs.csv       one row per (quant, image): run measurements + quality
  results/summary.csv    mean per (group, quant); group = drawn (syn_*) / photo_illust; logos excluded
  results/detail_variants.csv  reduced-detail variants (<stem>__<variant>) vs their original
  outputs/compare/<stem>.png  input | baseline | F16 | Q8_0 | Q5_K_M | Q4_K_M

Quality = SSIM (scikit-image, grayscale, data_range 255) computed on the image's
content region only. The model draws in a 1024 viewBox that maps onto the
2048 padded canvas; the gray padding is not drawn, so it is cropped away.
Renders are composited onto white, resized so the long edge is 512 px (keeps
the score about shapes and colours, not anti-aliasing), then compared:
  ssim_vs_baseline : render vs baseline render (needs a finished baseline)
  ssim_vs_input    : render vs the preprocessed input the model actually saw
A run that produced no renderable SVG gets empty quality fields.

Usage:
    uv run python scripts/evaluate.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
QUANTS = ["F16", "Q8_0", "Q5_K_M", "Q4_K_M"]
SIZE = 2048
EVAL_LONG = 512


def content_box(src: Path) -> tuple[int, int, int, int]:
    """Where ImageOps.pad put the original image inside the 2048 canvas."""
    with Image.open(src) as im:
        w, h = im.size
    if w >= h:
        nw, nh = SIZE, round(h * SIZE / w)
    else:
        nw, nh = round(w * SIZE / h), SIZE
    x0, y0 = (SIZE - nw) // 2, (SIZE - nh) // 2
    return x0, y0, x0 + nw, y0 + nh


def load_render(path: Path, box) -> Image.Image | None:
    if not path.exists():
        return None
    im = Image.open(path).convert("RGBA")
    if im.size != (SIZE, SIZE):
        im = im.resize((SIZE, SIZE), Image.LANCZOS)
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    return bg.convert("RGB").crop(box)


def small_gray(im: Image.Image) -> np.ndarray:
    w, h = im.size
    s = EVAL_LONG / max(w, h)
    return np.asarray(im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS).convert("L"))


def ssim(a: Image.Image | None, b: Image.Image | None) -> float | None:
    if a is None or b is None:
        return None
    return round(float(structural_similarity(small_gray(a), small_gray(b), data_range=255)), 4)


def compare_sheet(stem: str, box, cells: list[tuple[str, Image.Image | None]]) -> None:
    W = 360
    bw, bh = box[2] - box[0], box[3] - box[1]
    H = round(W * bh / bw)
    sheet = Image.new("RGB", (W * len(cells), H + 28), "white")
    d = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    for i, (label, im) in enumerate(cells):
        if im is not None:
            sheet.paste(im.resize((W, H), Image.LANCZOS), (i * W, 28))
        else:
            d.rectangle((i * W, 28, (i + 1) * W - 1, H + 27), fill=(235, 235, 235))
            d.text((i * W + 10, 28 + H // 2), "no SVG", fill=(200, 0, 0), font=font)
        d.text((i * W + 6, 4), label, fill=(0, 0, 0), font=font)
    out = ROOT / "outputs/compare" / f"{stem}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


def main() -> None:
    rows = []
    stems = sorted({p.parent.name for q in QUANTS for p in (ROOT / "outputs" / q).glob("*/meta.json")})
    for stem in stems:
        orig, _, variant = stem.partition("__")
        src = next((ROOT / "test_images").glob(f"{orig}.*"))
        box = content_box(src)
        inp = Image.open(ROOT / "outputs/_inputs" / f"{stem}.png").convert("RGB").crop(box)
        orig_inp_p = ROOT / "outputs/_inputs" / f"{orig}.png"
        if not orig_inp_p.exists():
            from preprocess import prepare
            prepare(src, space_jpeg=True).save(orig_inp_p)
        orig_inp = Image.open(orig_inp_p).convert("RGB").crop(box)
        bmeta_p = ROOT / "baseline" / stem / "meta.json"
        bmeta = json.loads(bmeta_p.read_text()) if bmeta_p.exists() else {}
        base = load_render(ROOT / "baseline" / stem / "render.png", box) if bmeta.get("rendered") else None
        cells = [("input", inp), ("baseline (Space)", base)]
        for q in QUANTS:
            mp = ROOT / "outputs" / q / stem / "meta.json"
            if not mp.exists():
                continue
            m = json.loads(mp.read_text())
            r = load_render(ROOT / "outputs" / q / stem / "render.png", box) if m.get("rendered") else None
            cells.append((f"{q} ({m['output_tokens']} tok, {m['stop_reason']})", r))
            rows.append({
                "variant": variant or "original",
                "source_image": orig,
                **{k: m.get(k) for k in ("quant", "image", "stop_reason", "svg_found", "parsed", "rendered",
                                         "n_elements", "n_paths", "output_tokens", "load_s", "image_encode_s",
                                         "time_to_first_output_s", "generation_s", "tok_per_s", "total_s",
                                         "peak_footprint_gb", "max_rss_gb", "llama_cpp")},
                "baseline_finished": bmeta.get("finished"),
                "baseline_tokens": bmeta.get("total_tokens"),
                "ssim_vs_baseline": ssim(r, base),
                "ssim_vs_input": ssim(r, inp),
                "ssim_vs_original": ssim(r, orig_inp),
                "baseline_ssim_vs_input": ssim(base, inp),
            })
        compare_sheet(stem, box, cells)

    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    if not rows:
        print("no runs found")
        return
    variant_rows = [r for r in rows if r["variant"] != "original"]
    if variant_rows:
        vr = sorted([r for r in rows if r["source_image"] in {x["source_image"] for x in variant_rows}
                     and r["quant"] in {x["quant"] for x in variant_rows}],
                    key=lambda r: (r["source_image"], r["quant"], r["variant"] != "original", r["variant"]))
        with (res / "detail_variants.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(vr[0].keys()))
            w.writeheader()
            w.writerows(vr)
    rows = [r for r in rows if r["variant"] == "original"]
    if not rows:
        return
    with (res / "runs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def mean(vals):
        v = [x for x in vals if isinstance(x, (int, float))]
        return round(sum(v) / len(v), 3) if v else None

    def group(stem: str) -> str | None:
        if stem.startswith("syn_logo"):
            return None                      # use-case trial, not part of the quant comparison
        return "drawn" if stem.startswith("syn_") else "photo_illust"

    summary = []
    for g in ("drawn", "photo_illust"):
      for q in QUANTS:
        rs = [r for r in rows if r["quant"] == q and group(r["source_image"]) == g]
        if not rs:
            continue
        ok = [r for r in rs if r["parsed"] and r["rendered"]]
        summary.append({
            "group": g,
            "quant": q,
            "mean_total_s_valid": mean([r["total_s"] for r in ok]),
            "n_images": len(rs),
            "valid_svg_rate": round(sum(1 for r in rs if r["parsed"] and r["rendered"]) / len(rs), 3),
            "loops": sum(1 for r in rs if str(r["stop_reason"]).startswith("loop")),
            "mean_tokens": mean([r["output_tokens"] for r in rs]),
            "mean_tok_per_s": mean([r["tok_per_s"] for r in rs]),
            "mean_load_s": mean([r["load_s"] for r in rs]),
            "mean_image_encode_s": mean([r["image_encode_s"] for r in rs]),
            "mean_total_s": mean([r["total_s"] for r in rs]),
            "max_peak_footprint_gb": max((r["peak_footprint_gb"] or 0) for r in rs),
            "mean_ssim_vs_baseline": mean([r["ssim_vs_baseline"] for r in rs]),
            "mean_ssim_vs_input": mean([r["ssim_vs_input"] for r in rs]),
        })
    with (res / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
