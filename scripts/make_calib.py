"""Build a calibration set for scripts/check_alignment.py: varied aspect ratios + RGBA inputs.

    python scripts/make_calib.py OUT_DIR

Everything is drawn here or taken from scikit-image's bundled sample data
(coffee, logo), so nothing is downloaded. Internal calibration only -- do not
use these images as release demos.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def icon(w=512, h=512):
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([40, 40, w - 40, h - 40], radius=90, fill="#2f6fde")
    d.ellipse([150, 120, 362, 332], fill="white")
    d.polygon([(256, 300), (170, 420), (342, 420)], fill="#ffd23f")
    return im


def chart(w=1280, h=720):
    im = Image.new("RGB", (w, h), "#fbfbfd")
    d = ImageDraw.Draw(im)
    d.text((60, 30), "Quarterly revenue", fill="#222", font=font(36))
    x0, y0, x1, y1 = 100, 110, w - 60, h - 80
    d.line([x0, y1, x1, y1], fill="#333", width=3)
    d.line([x0, y0, x0, y1], fill="#333", width=3)
    vals = [0.35, 0.6, 0.45, 0.8, 0.7, 0.92]
    bw = (x1 - x0) / len(vals)
    pts = []
    for i, v in enumerate(vals):
        bx = x0 + i * bw + bw * 0.2
        top = y1 - v * (y1 - y0)
        d.rectangle([bx, top, bx + bw * 0.6, y1], fill="#4c9be8")
        pts.append((bx + bw * 0.3, top - 30))
        d.text((bx + bw * 0.15, y1 + 12), f"Q{i + 1}", fill="#333", font=font(24))
    d.line(pts, fill="#e8574c", width=5)
    return im


def mobile_ui(w=540, h=960):
    im = Image.new("RGB", (w, h), "#f2f3f7")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, 110], fill="#1d1f2b")
    d.text((30, 38), "Settings", fill="white", font=font(36))
    for i, label in enumerate(["Wi-Fi", "Bluetooth", "Notifications", "Battery"]):
        y = 150 + i * 120
        d.rounded_rectangle([24, y, w - 24, y + 96], radius=18, fill="white")
        d.text((54, y + 30), label, fill="#222", font=font(30))
        on = i % 2 == 0
        d.rounded_rectangle([w - 140, y + 28, w - 54, y + 68], radius=20, fill="#34c759" if on else "#c7c7cc")
        cx = w - 74 if on else w - 120
        d.ellipse([cx - 16, y + 32, cx + 16, y + 64], fill="white")
    d.rounded_rectangle([60, h - 160, w - 60, h - 80], radius=40, fill="#2f6fde")
    d.text((w // 2 - 60, h - 138), "Save", fill="white", font=font(34))
    return im


def banner(w=1500, h=300):  # extreme 5:1
    im = Image.new("RGB", (w, h), "#ffe8d6")
    d = ImageDraw.Draw(im)
    for i in range(6):
        d.ellipse([60 + i * 230, 80, 200 + i * 230, 220], fill=["#cb997e", "#6b705c", "#a5a58d"][i % 3])
    d.text((1100, 120), "SALE", fill="#3a3a3a", font=font(70))
    return im


def tiny(w=96, h=64):
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    d.rectangle([10, 10, 50, 54], fill="#d62828")
    d.ellipse([58, 18, 86, 46], fill="#003049")
    return im


def photo():
    from skimage import data

    return Image.fromarray(data.coffee())  # 600x400, CC0 per skimage docs


def logo_rgba(w=500, h=500):  # icon-style logo on a transparent background, with a soft drop shadow
    from PIL import ImageFilter

    shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).ellipse([70, 80, 450, 460], fill=(0, 0, 0, 110))
    im = Image.alpha_composite(Image.new("RGBA", (w, h), (0, 0, 0, 0)), shadow.filter(ImageFilter.GaussianBlur(12)))
    d = ImageDraw.Draw(im)
    d.ellipse([50, 50, 430, 430], fill=(232, 87, 76, 255))
    d.polygon([(180, 140), (180, 340), (350, 240)], fill=(255, 255, 255, 255))
    return im


def sticker_rgba():
    from skimage import data

    src = Image.fromarray(data.coffee()).crop((100, 0, 500, 400))
    mask = Image.new("L", src.size, 0)
    ImageDraw.Draw(mask).ellipse([20, 20, 380, 380], fill=255)
    out = src.convert("RGBA")
    out.putalpha(mask)
    return out


def badge_rgba(w=600, h=200):
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([10, 10, w - 10, h - 10], radius=90, fill=(46, 196, 182, 255))
    d.text((150, 60), "VERIFIED", fill=(255, 255, 255, 255), font=font(64))
    return im


MAKERS = {
    "icon_1x1": icon, "chart_16x9": chart, "ui_9x16": mobile_ui, "banner_5x1": banner, "tiny_3x2": tiny,
    "photo_3x2": photo, "logo_rgba": logo_rgba, "sticker_rgba": sticker_rgba, "badge_rgba_3x1": badge_rgba,
}


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "calib")
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in MAKERS.items():
        im = fn()
        im.save(out / f"{name}.png")
        alpha = np.array(im.getchannel("A")) if im.mode == "RGBA" else None
        extra = f", transparent px {(alpha < 16).mean():.0%}" if alpha is not None else ""
        print(f"{name}.png {im.size[0]}x{im.size[1]} {im.mode}{extra}")


if __name__ == "__main__":
    main()
