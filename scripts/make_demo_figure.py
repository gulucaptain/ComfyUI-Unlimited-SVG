"""README demo figures: source PNG vs Unlimited-SVG result on a checkerboard (shows transparency).

    python scripts/make_demo_figure.py OUT_DIR SRC1.png:OUT1.svg [SRC2.png:OUT2.svg ...]

Writes OUT_DIR/<stem>.compare.png per pair and OUT_DIR/hero.png with all pairs as rows.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from usvg_studio.render import render_rgba  # noqa: E402
from usvg_studio.svgio import stats  # noqa: E402

PANEL = 512
PAD = 24
LABEL_H = 64
BG = (250, 250, 251)
INK = (40, 42, 48)
MUTED = (110, 114, 124)


def font(size, bold=False):
    names = ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "Arial Bold.ttf" if bold else "Arial.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def checker(size, cell=16):
    yy, xx = np.mgrid[:size, :size]
    on = ((yy // cell + xx // cell) % 2).astype(bool)
    a = np.where(on[..., None], 236, 252).astype(np.uint8)
    return Image.fromarray(np.repeat(a, 3, axis=2))


def on_checker(rgba: Image.Image) -> Image.Image:
    rgba = rgba.convert("RGBA")
    rgba.thumbnail((PANEL, PANEL), Image.Resampling.LANCZOS)
    base = checker(PANEL)
    base.paste(rgba, ((PANEL - rgba.width) // 2, (PANEL - rgba.height) // 2), rgba)
    return base


def human(n):
    return f"{n / 1024:.0f} KB" if n >= 10240 else f"{n / 1024:.1f} KB"


def pair_figure(src: Path, svg_path: Path) -> Image.Image:
    src_im = Image.open(src)
    svg = svg_path.read_text(encoding="utf-8")
    st = stats(svg)
    w, h = src_im.size
    s = PANEL / max(w, h)
    svg_im = Image.fromarray(render_rgba(svg, max(1, round(w * s)), max(1, round(h * s))))
    W = PAD * 3 + PANEL * 2
    H = PAD * 2 + PANEL + LABEL_H
    fig = Image.new("RGB", (W, H), BG)
    fig.paste(on_checker(src_im), (PAD, PAD))
    fig.paste(on_checker(svg_im), (PAD * 2 + PANEL, PAD))
    d = ImageDraw.Draw(fig)
    y = PAD + PANEL + 12
    d.text((PAD, y), f"Input PNG  {w}×{h}", fill=INK, font=font(20, True))
    d.text((PAD, y + 28), f"{human(src.stat().st_size)}, raster", fill=MUTED, font=font(17))
    x = PAD * 2 + PANEL
    d.text((x, y), "Unlimited-SVG output", fill=INK, font=font(20, True))
    d.text((x, y + 28), f"{human(st.bytes)}, {st.n_drawables} editable elements, any size", fill=MUTED, font=font(17))
    return fig


def row_figure(pairs, panel=200, gap=8, pair_gap=40, pad=16, label_h=40) -> Image.Image:
    """Compact README banner: all pairs side by side, 'PNG → SVG' with one-line sizes under each."""
    pair_w = panel * 2 + gap
    W = pad * 2 + len(pairs) * pair_w + (len(pairs) - 1) * pair_gap
    H = pad * 2 + panel + label_h
    fig = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(fig)
    for i, (src, svg_path) in enumerate(pairs):
        src_im = Image.open(src)
        svg = svg_path.read_text(encoding="utf-8")
        st = stats(svg)
        w, h = src_im.size
        s = PANEL / max(w, h)  # render at the same size on_checker() fits the source to, then shrink both alike
        svg_im = Image.fromarray(render_rgba(svg, max(1, round(w * s)), max(1, round(h * s))))
        x = pad + i * (pair_w + pair_gap)
        for j, im in enumerate((src_im, svg_im)):
            tile = on_checker(im).resize((panel, panel), Image.Resampling.LANCZOS)
            fig.paste(tile, (x + j * (panel + gap), pad))
        y = pad + panel + 8
        d.text((x, y), f"PNG {human(src.stat().st_size)}", fill=MUTED, font=font(15))
        d.text((x + panel + gap, y), f"SVG {human(st.bytes)} · {st.n_drawables} shapes", fill=INK, font=font(15, True))
    return fig


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    figs, pairs = [], []
    for spec in sys.argv[2:]:
        src, svg = (Path(p) for p in spec.split(":"))
        pairs.append((src, svg))
        fig = pair_figure(src, svg)
        fig.save(out / f"{src.stem}.compare.png", optimize=True)
        figs.append(fig)
        print("wrote", out / f"{src.stem}.compare.png")
    if figs:
        hero = Image.new("RGB", (figs[0].width, sum(f.height for f in figs)), BG)
        y = 0
        for f in figs:
            hero.paste(f, (0, y))
            y += f.height
        hero.save(out / "hero.png", optimize=True)
        print("wrote", out / "hero.png", hero.size)
        row = row_figure(pairs)
        row.save(out / "hero_row.png", optimize=True)
        print("wrote", out / "hero_row.png", row.size)


if __name__ == "__main__":
    main()
