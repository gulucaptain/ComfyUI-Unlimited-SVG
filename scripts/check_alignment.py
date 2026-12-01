"""Calibration: vectorize a folder and measure alignment + transparency.

    python scripts/check_alignment.py IMAGES_DIR OUT_DIR --url http://127.0.0.1:10000/v1

Per image it records what coordinate system the model actually wrote (viewBox /
width / height), then measures alignment twice:
  * canvas: raw SVG rendered at 2048x2048 vs the padded model input  -> is the model's
    coordinate system the input canvas (independent of our post-processing)?
  * frame:  final SVG (after unpad) at the original size vs the source -> is unpad right?
For RGBA sources it also checks for a "white box" on a dark backdrop.

Our pass bar: |shift| <= 1 px and edge chamfer median <= 1.5 px on the frame metric;
no white box (leak_on_dark ~ 0) for transparent PNGs.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from usvg_studio.align import alpha_report, edge_chamfer, phase_shift  # noqa: E402
from usvg_studio.backends import GenConfig, make_backend  # noqa: E402
from usvg_studio.preprocess import flatten_alpha, prepare  # noqa: E402
from usvg_studio.render import render_rgb, render_rgba  # noqa: E402
from usvg_studio.svgio import dedupe_ids, extract_svg, parse  # noqa: E402
from usvg_studio.vectorize import VectorizeOptions, postprocess  # noqa: E402

CANVAS_EVAL = 512  # canvas metric is computed at 512 and reported in 2048-canvas pixels


def side_by_side(*arrs):
    h = max(a.shape[0] for a in arrs)
    out = Image.new("RGB", (sum(a.shape[1] for a in arrs), h), "white")
    x = 0
    for a in arrs:
        out.paste(Image.fromarray(a[..., :3]), (x, 0))
        x += a.shape[1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("out")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--url", default="http://127.0.0.1:10000/v1")
    ap.add_argument("--max-new-tokens", type=int, default=30000)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    be = make_backend(args.backend, **({"base_url": args.url} if args.backend == "vllm" else {}))
    files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    rows = []
    for f in files:
        row = {"file": f.name}
        try:
            with Image.open(f) as im:
                im.load()
                src_img = im.copy()
            prep = prepare(src_img)
            res = be.generate(prep.image, GenConfig(temperature=0.0, max_new_tokens=args.max_new_tokens))
            (out / f"{f.stem}.raw.txt").write_text(res.raw, encoding="utf-8")
            ex = extract_svg(res.raw)
            root = parse(ex.svg)
            row.update(size=f"{src_img.width}x{src_img.height}", mode=src_img.mode,
                       raw_viewBox=root.get("viewBox"), raw_width=root.get("width"), raw_height=root.get("height"),
                       pad=json.dumps(prep.pad.as_dict()), seconds=round(res.seconds, 2), tokens=res.n_tokens,
                       truncated=int(ex.truncated))

            # canvas metric: model coordinate system vs its own input
            c_ref = np.array(prep.image.resize((CANVAS_EVAL, CANVAS_EVAL), Image.Resampling.LANCZOS))
            c_svg = render_rgb(dedupe_ids(ex.svg)[0], CANVAS_EVAL, CANVAS_EVAL, background="#7f7f7f")
            k = prep.pad.canvas / CANVAS_EVAL
            dy, dx = phase_shift(c_ref, c_svg)
            ch = edge_chamfer(c_ref, c_svg)
            row.update(canvas_dy=round(dy * k, 2), canvas_dx=round(dx * k, 2),
                       canvas_chamfer=None if ch is None else round(ch * k, 2))

            # frame metric: final SVG vs source at the original size
            svg, truncated, notes = postprocess(res.raw, prep.pad, prep.alpha, VectorizeOptions())
            (out / f"{f.stem}.svg").write_text(svg, encoding="utf-8")
            w, h = src_img.width, src_img.height
            f_ref = np.array(flatten_alpha(src_img))
            f_svg = render_rgb(svg, w, h)
            dy, dx = phase_shift(f_ref, f_svg)
            ch = edge_chamfer(f_ref, f_svg)
            row.update(frame_dy=round(dy, 2), frame_dx=round(dx, 2),
                       frame_chamfer=None if ch is None else round(ch, 2), notes=" | ".join(notes))
            panels = [f_ref, f_svg, (0.5 * f_ref + 0.5 * f_svg).astype(np.uint8)]

            if prep.alpha is not None:
                on_black = render_rgba(svg, w, h, background="#000000")
                plain = render_rgba(svg, w, h)
                rep = alpha_report(prep.alpha, on_black, plain[..., 3])
                row.update(transparent_share=round(rep.transparent_share, 3),
                           leak_on_dark=round(rep.leak_on_dark, 4), alpha_iou=round(rep.alpha_iou, 3))
                panels.append(on_black[..., :3])
            side_by_side(*panels).save(out / f"{f.stem}.compare.png")
            row["ok"] = 1
        except Exception as e:  # failures are data
            row.update(ok=0, error=f"{type(e).__name__}: {e}")
            traceback.print_exc()
        rows.append(row)
        print(json.dumps(row), flush=True)

    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "file", k))
    with open(out / "alignment.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out / 'alignment.csv'}")


if __name__ == "__main__":
    main()
