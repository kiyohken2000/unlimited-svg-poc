"""Generate the synthetic test images for the Unlimited-SVG PoC.

These images are drawn from scratch, so they carry no third-party copyright.
They cover the "drawn" categories of HANDOFF step 1 (icons / shapes, diagrams
and charts, CAD-style line art, diagrams with text). Photos and illustrations
come from the user and are not produced here.

Usage:
    uv run python scripts/make_synthetic_images.py [--out test_images]

Output is deterministic for a given set of library versions (see uv.lock).
Japanese text needs a CJK font; on macOS Hiragino is used, otherwise pass
--jp-font PATH.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

JP_FONT_CANDIDATES = [
    "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
]
LATIN_FONT_CANDIDATES = [
    "/System/Library/Fonts/Helvetica.ttc",
]

SS = 4  # supersampling factor for antialiased PIL drawing


def _font(candidates: list[str], size: int, override: str | None = None) -> ImageFont.FreeTypeFont:
    paths = [override] if override else candidates
    for p in paths:
        if p and Path(p).exists():
            return ImageFont.truetype(p, size)
    # matplotlib ships DejaVu Sans; good enough for Latin text
    dejavu = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
    return ImageFont.truetype(str(dejavu), size)


def _canvas(w: int, h: int, bg=(255, 255, 255, 255)):
    img = Image.new("RGBA", (w * SS, h * SS), bg)
    return img, ImageDraw.Draw(img)


def _finish(img: Image.Image, w: int, h: int, path: Path, keep_alpha: bool = False) -> None:
    img = img.resize((w, h), Image.LANCZOS)
    if not keep_alpha:
        img = img.convert("RGB")
    img.save(path, optimize=True)
    print(f"wrote {path} ({w}x{h}, {'RGBA' if keep_alpha else 'RGB'})")


def s(v):
    """Scale a coordinate (or tuple of coordinates) to the supersampled canvas."""
    if isinstance(v, (tuple, list)):
        return type(v)(s(x) for x in v)
    return v * SS


# --------------------------------------------------------------------------
# 1. Flat icon on a transparent background (also tests white compositing)
# --------------------------------------------------------------------------
def icon_flat(out: Path) -> None:
    w = h = 512
    img, d = _canvas(w, h, (0, 0, 0, 0))
    # rounded square badge
    d.rounded_rectangle(s((32, 32, 480, 480)), radius=s(96), fill=(37, 99, 235, 255))
    # gear: ring of teeth + body + hole
    cx, cy, r_body, r_tooth = 256, 256, 120, 158
    for i in range(8):
        a = i * math.pi / 4
        pts = []
        for da, rr in ((-0.17, r_body - 5), (-0.12, r_tooth), (0.12, r_tooth), (0.17, r_body - 5)):
            pts.append((cx + rr * math.cos(a + da), cy + rr * math.sin(a + da)))
        d.polygon(s(pts), fill=(250, 204, 21, 255))
    d.ellipse(s((cx - r_body, cy - r_body, cx + r_body, cy + r_body)), fill=(250, 204, 21, 255))
    d.ellipse(s((cx - 52, cy - 52, cx + 52, cy + 52)), fill=(37, 99, 235, 255))
    # small accent dot
    d.ellipse(s((392, 72, 440, 120)), fill=(239, 68, 68, 255))
    _finish(img, w, h, out / "syn_icon_flat.png", keep_alpha=True)


# --------------------------------------------------------------------------
# 2. Basic shapes, non-square canvas (tests padding to the 2048 square)
# --------------------------------------------------------------------------
def shapes_basic(out: Path) -> None:
    w, h = 1024, 640
    img, d = _canvas(w, h, (248, 250, 252, 255))
    d.rectangle(s((60, 80, 300, 300)), fill=(220, 38, 38, 255))
    d.ellipse(s((380, 80, 620, 320)), fill=(22, 163, 74, 255))
    d.polygon(s([(820, 70), (960, 320), (680, 320)]), fill=(234, 179, 8, 255))
    # 5-point star
    cx, cy, ro, ri = 180, 470, 120, 50
    star = []
    for i in range(10):
        r = ro if i % 2 == 0 else ri
        a = -math.pi / 2 + i * math.pi / 5
        star.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    d.polygon(s(star), fill=(147, 51, 234, 255))
    # outlined rounded rect + overlapping semi-transparent circles
    d.rounded_rectangle(s((360, 380, 620, 580)), radius=s(32), outline=(15, 23, 42, 255), width=s(8))
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.ellipse(s((690, 370, 870, 550)), fill=(59, 130, 246, 170))
    od.ellipse(s((790, 410, 970, 590)), fill=(236, 72, 153, 170))
    img = Image.alpha_composite(img, overlay)
    _finish(img, w, h, out / "syn_shapes_basic.png")


# --------------------------------------------------------------------------
# 3. Flowchart (boxes, diamond, arrows, short English labels)
# --------------------------------------------------------------------------
def _arrow(d: ImageDraw.ImageDraw, p0, p1, color=(30, 41, 59, 255), width=4, head=16):
    d.line(s([p0, p1]), fill=color, width=s(width))
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    left = (p1[0] - head * math.cos(ang - 0.4), p1[1] - head * math.sin(ang - 0.4))
    right = (p1[0] - head * math.cos(ang + 0.4), p1[1] - head * math.sin(ang + 0.4))
    d.polygon(s([p1, left, right]), fill=color)


def _centered_text(d, box, text, font, fill=(15, 23, 42, 255)):
    x0, y0, x1, y1 = s(box)
    bb = d.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    d.text(((x0 + x1 - tw) / 2 - bb[0], (y0 + y1 - th) / 2 - bb[1]), text, font=font, fill=fill)


def flowchart(out: Path, jp_font: str | None) -> None:
    w, h = 1000, 1100
    img, d = _canvas(w, h)
    f = _font(LATIN_FONT_CANDIDATES, s(30))
    fs = _font(LATIN_FONT_CANDIDATES, s(24))
    blue, green, amber = (219, 234, 254, 255), (220, 252, 231, 255), (254, 243, 199, 255)
    ink = (30, 41, 59, 255)

    def box(b, text, fill):
        d.rounded_rectangle(s(b), radius=s(18), fill=fill, outline=ink, width=s(4))
        _centered_text(d, b, text, f)

    box((350, 50, 650, 140), "Start", green)
    box((300, 220, 700, 320), "Load image", blue)
    # decision diamond
    dm = [(500, 400), (690, 500), (500, 600), (310, 500)]
    d.polygon(s(dm), fill=amber, outline=ink, width=s(4))
    _centered_text(d, (330, 450, 670, 550), "Valid SVG?", f)
    box((300, 690, 700, 790), "Render PNG", blue)
    box((350, 900, 650, 990), "End", green)
    box((760, 450, 960, 550), "Retry", (254, 226, 226, 255))

    _arrow(d, (500, 140), (500, 218))
    _arrow(d, (500, 320), (500, 398))
    _arrow(d, (500, 600), (500, 688))
    _arrow(d, (500, 790), (500, 898))
    _arrow(d, (690, 500), (758, 500))
    # retry loops back up to "Load image"
    d.line(s([(860, 450), (860, 270)]), fill=ink, width=s(4))
    _arrow(d, (860, 270), (702, 270))
    _centered_text(d, (510, 610, 590, 670), "yes", fs)
    _centered_text(d, (690, 455, 760, 495), "no", fs)
    _finish(img, w, h, out / "syn_flowchart.png")


# --------------------------------------------------------------------------
# 4. Chart (bars + line + axes + legend), matplotlib
# --------------------------------------------------------------------------
def chart(out: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "poc"})
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"]
    sales = [42, 55, 48, 63, 71, 66, 80, 92]
    rate = [3.1, 3.4, 3.0, 3.8, 4.2, 4.0, 4.6, 5.1]
    fig, ax = plt.subplots(figsize=(12.8, 8.0), dpi=100)
    ax.bar(months, sales, color="#60a5fa", label="Sales (k units)")
    ax.set_ylabel("Sales (k units)")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", color="#e5e7eb")
    ax.set_axisbelow(True)
    ax2 = ax.twinx()
    ax2.plot(months, rate, color="#dc2626", marker="o", linewidth=3, label="Conversion (%)")
    ax2.set_ylabel("Conversion (%)")
    ax2.set_ylim(0, 6)
    ax.set_title("Monthly sales and conversion", fontsize=18)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left")
    fig.tight_layout()
    path = out / "syn_chart_bar_line.png"
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)
    print(f"wrote {path} (1280x800, RGB)")


# --------------------------------------------------------------------------
# 5. CAD-style line drawing: plate with holes, centre lines, dimensions
# --------------------------------------------------------------------------
def _dashed(d, p0, p1, dash=14, gap=8, width=2, color=(0, 0, 0, 255)):
    x0, y0 = p0
    x1, y1 = p1
    L = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    t = 0.0
    while t < L:
        e = min(t + dash, L)
        d.line(s([(x0 + ux * t, y0 + uy * t), (x0 + ux * e, y0 + uy * e)]), fill=color, width=s(width))
        t = e + gap


def cad_lineart(out: Path) -> None:
    w, h = 1400, 1000
    img, d = _canvas(w, h)
    k = (0, 0, 0, 255)
    f = _font(LATIN_FONT_CANDIDATES, s(26))
    # outer plate with chamfered corners
    plate = [(250, 200), (1100, 200), (1150, 250), (1150, 750), (1100, 800), (250, 800), (200, 750), (200, 250)]
    d.polygon(s(plate), outline=k, width=s(5))
    # central bore + concentric counterbore
    cx, cy = 675, 500
    for r, wd in ((150, 5), (95, 5)):
        d.ellipse(s((cx - r, cy - r, cx + r, cy + r)), outline=k, width=s(wd))
    # four mounting holes
    for hx, hy in ((320, 320), (1030, 320), (320, 680), (1030, 680)):
        d.ellipse(s((hx - 35, hy - 35, hx + 35, hy + 35)), outline=k, width=s(4))
        _dashed(d, (hx - 55, hy), (hx + 55, hy), dash=10, gap=6)
        _dashed(d, (hx, hy - 55), (hx, hy + 55), dash=10, gap=6)
    # slot
    d.rounded_rectangle(s((560, 690, 790, 750)), radius=s(30), outline=k, width=s(4))
    # centre lines
    _dashed(d, (150, cy), (1200, cy), dash=30, gap=8)
    _dashed(d, (cx, 150), (cx, 850), dash=30, gap=8)
    # horizontal overall dimension
    y = 900
    d.line(s([(200, 810), (200, 920)]), fill=k, width=s(2))
    d.line(s([(1150, 760), (1150, 920)]), fill=k, width=s(2))
    _arrow(d, (600, y), (202, y), color=k, width=2, head=18)
    _arrow(d, (750, y), (1148, y), color=k, width=2, head=18)
    _centered_text(d, (600, y - 22, 750, y + 22), "950", f, fill=k)
    # vertical overall dimension
    x = 80
    d.line(s([(190, 200), (60, 200)]), fill=k, width=s(2))
    d.line(s([(190, 800), (60, 800)]), fill=k, width=s(2))
    _arrow(d, (x, 450), (x, 202), color=k, width=2, head=18)
    _arrow(d, (x, 550), (x, 798), color=k, width=2, head=18)
    _centered_text(d, (x - 50, 470, x + 50, 530), "600", f, fill=k)
    # diameter callout
    d.line(s([(cx + 106, cy - 106), (900, 120)]), fill=k, width=s(2))
    d.line(s([(900, 120), (1060, 120)]), fill=k, width=s(2))
    d.text(s((910, 82)), "Ø300", font=f, fill=k)
    _finish(img, w, h, out / "syn_cad_lineart.png")


# --------------------------------------------------------------------------
# 6. Diagram with text (Japanese + English labels, callouts)
# --------------------------------------------------------------------------
def text_diagram(out: Path, jp_font: str | None) -> None:
    w, h = 1280, 900
    img, d = _canvas(w, h, (255, 255, 255, 255))
    title = _font(JP_FONT_CANDIDATES, s(44), jp_font)
    body = _font(JP_FONT_CANDIDATES, s(28), jp_font)
    small = _font(JP_FONT_CANDIDATES, s(22), jp_font)
    ink = (17, 24, 39, 255)
    d.text(s((60, 40)), "画像から SVG への変換フロー", font=title, fill=ink)
    d.line(s([(60, 110), (1220, 110)]), fill=(209, 213, 219, 255), width=s(3))

    cols = [
        ((60, 200, 380, 420), "入力画像", "PNG / JPEG", (224, 242, 254, 255)),
        ((480, 200, 800, 420), "ビジョンエンコーダ", "1024 tokens", (237, 233, 254, 255)),
        ((900, 200, 1220, 420), "SVG 生成", "<path d=...>", (220, 252, 231, 255)),
    ]
    for b, jp, en, fill in cols:
        d.rounded_rectangle(s(b), radius=s(20), fill=fill, outline=ink, width=s(3))
        x0, y0, x1, y1 = b
        _centered_text(d, (x0, y0 + 40, x1, y0 + 110), jp, body, fill=ink)
        _centered_text(d, (x0, y0 + 120, x1, y0 + 180), en, small, fill=(75, 85, 99, 255))
    _arrow(d, (380, 310), (478, 310), color=ink, width=4, head=18)
    _arrow(d, (800, 310), (898, 310), color=ink, width=4, head=18)

    notes = [
        "① 長辺を 2048px に合わせ、グレーのキャンバス中央へ配置",
        "② 透明部分は白で合成してからエンコード",
        "③ 出力は 1 万トークンを超えることもある",
    ]
    d.rounded_rectangle(s((60, 500, 1220, 800)), radius=s(16), fill=(249, 250, 251, 255),
                        outline=(156, 163, 175, 255), width=s(2))
    d.text(s((90, 520)), "メモ (Notes)", font=body, fill=ink)
    for i, line in enumerate(notes):
        d.text(s((110, 590 + i * 62)), line, font=small, fill=ink)
    d.text(s((60, 840)), "Figure 1. Pipeline overview — v0.1", font=small, fill=(107, 114, 128, 255))
    _finish(img, w, h, out / "syn_text_diagram.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "test_images")
    ap.add_argument("--jp-font", default=None, help="Path to a CJK-capable font (default: Hiragino on macOS)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    icon_flat(args.out)
    shapes_basic(args.out)
    flowchart(args.out, args.jp_font)
    chart(args.out)
    cad_lineart(args.out)
    text_diagram(args.out, args.jp_font)


if __name__ == "__main__":
    main()
