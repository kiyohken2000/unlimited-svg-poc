"""Generate original (fictional) logo images for the "recover a vector logo" use case.

All names and marks are invented for this test. For each logo two files are written:
  test_images/syn_logo_<name>.png         clean 1024 px raster
  test_images/syn_logo_<name>_small.jpg   the realistic case: only a small, lossy copy
                                          survives (long edge 240 px, JPEG quality 60)

Usage:
    uv run python scripts/make_logo_images.py
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "test_images"
SS = 4
JP_BOLD = "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"
LATIN_BOLD = "/System/Library/Fonts/Avenir Next.ttc"


def font(path: str, size: int, index: int = 0) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size * SS, index=index)


def s(v):
    if isinstance(v, (tuple, list)):
        return type(v)(s(x) for x in v)
    return v * SS


def centered(d: ImageDraw.ImageDraw, cx: float, cy: float, text: str, f, fill):
    bb = d.textbbox((0, 0), text, font=f)
    d.text((cx * SS - (bb[2] - bb[0]) / 2 - bb[0], cy * SS - (bb[3] - bb[1]) / 2 - bb[1]), text, font=f, fill=fill)


def save(img: Image.Image, name: str) -> None:
    img = img.resize((img.width // SS, img.height // SS), Image.LANCZOS).convert("RGB")
    img.save(OUT / f"syn_logo_{name}.png", optimize=True)
    small = img.copy()
    small.thumbnail((240, 240), Image.LANCZOS)
    small.save(OUT / f"syn_logo_{name}_small.jpg", quality=60)
    print(f"wrote syn_logo_{name}.png / _small.jpg")


def bakery() -> None:
    """Circular emblem: 森のパン工房 / MORI BAKERY, two colours."""
    W = 1024
    brown, cream = (110, 66, 38, 255), (250, 240, 222, 255)
    img = Image.new("RGBA", (W * SS, W * SS), (255, 255, 255, 255))
    d = ImageDraw.Draw(img)
    c = W / 2
    d.ellipse(s((80, 80, W - 80, W - 80)), fill=brown)
    d.ellipse(s((120, 120, W - 120, W - 120)), fill=cream)
    d.ellipse(s((140, 140, W - 140, W - 140)), outline=brown, width=s(6))
    # wheat ear: stem + 4 pairs of grains
    d.line(s([(c, 330), (c, 560)]), fill=brown, width=s(10))
    for i in range(4):
        y = 350 + i * 50
        for side in (-1, 1):
            cx, cy = c + side * 30, y
            box = (cx - 22, cy - 38, cx + 22, cy + 38)
            grain = Image.new("RGBA", img.size, (0, 0, 0, 0))
            gd = ImageDraw.Draw(grain)
            gd.ellipse(s(box), fill=brown)
            grain = grain.rotate(side * -30, center=(cx * SS, cy * SS), resample=Image.BICUBIC)
            img.alpha_composite(grain)
    d = ImageDraw.Draw(img)
    d.ellipse(s((c - 20, 300, c + 20, 350)), fill=brown)
    centered(d, c, 650, "森のパン工房", font(JP_BOLD, 76), brown)
    centered(d, c, 745, "MORI BAKERY", font(LATIN_BOLD, 54, index=2), brown)
    centered(d, c, 810, "SINCE 2019", font(LATIN_BOLD, 30, index=2), brown)
    save(img, "bakery")


def novalink() -> None:
    """Geometric mark + wordmark, three flat colours, wide format."""
    W, H = 1400, 600
    navy, teal, coral = (22, 38, 74, 255), (20, 170, 160, 255), (245, 110, 90, 255)
    img = Image.new("RGBA", (W * SS, H * SS), (255, 255, 255, 255))
    d = ImageDraw.Draw(img)
    cx, cy, r = 280, 300, 190
    hexagon = [(cx + r * math.cos(math.pi / 6 + k * math.pi / 3), cy + r * math.sin(math.pi / 6 + k * math.pi / 3)) for k in range(6)]
    d.polygon(s(hexagon), fill=navy)
    tri1 = [(cx, cy - 120), (cx + 104, cy + 60), (cx - 104, cy + 60)]
    tri2 = [(cx, cy + 120), (cx + 104, cy - 60), (cx - 104, cy - 60)]
    d.polygon(s(tri1), fill=teal)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(overlay).polygon(s(tri2), fill=coral[:3] + (200,))
    img.alpha_composite(overlay)
    d = ImageDraw.Draw(img)
    d.ellipse(s((cx - 26, cy - 26, cx + 26, cy + 26)), fill=(255, 255, 255, 255))
    d.text(s((540, 190)), "NOVA", font=font(LATIN_BOLD, 150, index=2), fill=navy)
    d.text(s((540, 360)), "LINK", font=font(LATIN_BOLD, 150, index=2), fill=teal)
    save(img, "novalink")


def sakura_club() -> None:
    """Shield badge with a 5-petal flower and club name."""
    W, H = 900, 1100
    pink, dark, white = (232, 99, 140, 255), (60, 30, 60, 255), (255, 255, 255, 255)
    img = Image.new("RGBA", (W * SS, H * SS), (255, 255, 255, 255))
    d = ImageDraw.Draw(img)
    shield = [(110, 120), (790, 120), (790, 700), (450, 1040), (110, 700)]
    d.polygon(s(shield), fill=dark)
    inner = [(150, 160), (750, 160), (750, 685), (450, 975), (150, 685)]
    d.polygon(s(inner), fill=white)
    cx, cy = 450, 400
    for k in range(5):
        a = -math.pi / 2 + k * 2 * math.pi / 5
        px, py = cx + 95 * math.cos(a), cy + 95 * math.sin(a)
        petal = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(petal).ellipse(s((px - 62, py - 90, px + 62, py + 90)), fill=pink)
        petal = petal.rotate(-math.degrees(a) - 90, center=(px * SS, py * SS), resample=Image.BICUBIC)
        img.alpha_composite(petal)
    d = ImageDraw.Draw(img)
    d.ellipse(s((cx - 38, cy - 38, cx + 38, cy + 38)), fill=(250, 210, 90, 255))
    d.rectangle(s((190, 600, 710, 680)), fill=pink)
    centered(d, 450, 640, "SAKURA RUNNERS", font(LATIN_BOLD, 46, index=2), white)
    centered(d, 450, 755, "さくらランナーズ", font(JP_BOLD, 44), dark)
    save(img, "sakura_club")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    bakery()
    novalink()
    sakura_club()
