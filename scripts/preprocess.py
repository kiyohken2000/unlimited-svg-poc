"""Preprocessing shared by every pipeline in this PoC.

Reproduces the official recipe from the baidu/Unlimited-SVG model card
(infer_hf.py / infer_vllm.py):

  1. ImageOps.exif_transpose
  2. composite transparent pixels onto white (flatten_alpha)
  3. ImageOps.pad to 2048x2048, BICUBIC, gray (127,127,127), centred

The Hugging Face Space re-encodes every upload to JPEG quality 95 on the
server (``ImageOps.exif_transpose(img).convert("RGB").save(..., quality=95)``)
before the model sees it. To feed llama.cpp / MPS exactly the image the
baseline saw, ``prepare(..., space_jpeg=True)`` applies the same round trip.

Usage:
    uv run python scripts/preprocess.py IMAGE [--out OUT.png] [--space-jpeg]
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

from PIL import Image, ImageOps

SIZE = 2048
PAD_COLOR = (127, 127, 127)
SPACE_JPEG_QUALITY = 95


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent pixels onto white so they do not turn black (model card verbatim)."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def official(path: str | Path) -> Image.Image:
    """Model-card preprocessing: 2048x2048 RGB on a gray canvas."""
    with Image.open(path) as image:
        return ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(image)), (SIZE, SIZE),
            method=Image.Resampling.BICUBIC, color=PAD_COLOR,
        )


def space_jpeg_roundtrip(image: Image.Image) -> Image.Image:
    """What the Space does to an upload before inference (JPEG q95)."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, "JPEG", quality=SPACE_JPEG_QUALITY)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out.convert("RGB")


def prepare(path: str | Path, space_jpeg: bool = True) -> Image.Image:
    img = official(path)
    return space_jpeg_roundtrip(img) if space_jpeg else img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--space-jpeg", action="store_true", help="apply the Space's JPEG q95 round trip")
    args = ap.parse_args()
    out = args.out or args.image.with_name(args.image.stem + "_2048.png")
    prepare(args.image, args.space_jpeg).save(out)
    print(out)


if __name__ == "__main__":
    main()
