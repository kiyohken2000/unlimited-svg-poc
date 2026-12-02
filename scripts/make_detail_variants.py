"""Make reduced-detail variants of an image, to test whether simplifying the
input shortens the SVG (fewer tokens -> faster) and how much quality it costs.

The model always sees a 2048x2048 canvas, so plain resizing does not change the
encode cost; what should matter is how much fine detail is left. Variants:

  post16   colour-quantised to 16 colours (median cut, no dithering)
  post8    colour-quantised to 8 colours
  blur     Gaussian blur, radius = 0.4% of the long edge (~8 px at 2048)
  down512  long edge shrunk to 512 px (the pipeline scales it back up to 2048)

Output: outputs/_variants/<stem>__<variant>.png (not committed; derived from user images)

Usage:
    uv run python scripts/make_detail_variants.py test_images/photo_*.jpg test_images/illust_*.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/_variants"


def _rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def posterize(im: Image.Image, colors: int) -> Image.Image:
    return im.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB")


def blur(im: Image.Image) -> Image.Image:
    return im.filter(ImageFilter.GaussianBlur(radius=max(im.size) * 0.004))


def down(im: Image.Image, long_edge: int) -> Image.Image:
    s = long_edge / max(im.size)
    return im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)


VARIANTS = {
    "post16": lambda im: posterize(im, 16),
    "post8": lambda im: posterize(im, 8),
    "blur": blur,
    "down512": lambda im: down(im, 512),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for p in args.images:
        im = _rgb(p)
        for v in args.variants:
            out = OUT / f"{p.stem}__{v}.png"
            VARIANTS[v](im).save(out)
            print(out)


if __name__ == "__main__":
    main()
