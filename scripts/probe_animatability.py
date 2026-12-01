"""Gate experiment: are Unlimited-SVG outputs structured enough to animate?

For each SVG (optionally with a driving video of the same stem) it measures:
  * fragmentation - visible elements, share of tiny elements (< 0.05% of the
    frame), elements needed to cover 90% of the picture;
  * with a video: number of motion groups, share of pixels that move, and the
    reconstruction PSNR of the animated SVG against the video (higher = the
    rigid-group model explains the motion).

    python scripts/probe_animatability.py SVG_DIR [--videos VIDEO_DIR] --out probe.csv

Pass criterion we proposed: median elements-for-90%-coverage <= 200 and, with
videos, mean whole-frame reconstruction PSNR >= 24 dB.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from usvg_studio.animate import AnimateOptions, animate, psnr, render_frames  # noqa: E402
from usvg_studio.animate.flow import load_video  # noqa: E402
from usvg_studio.labelmap import coverage, label_map  # noqa: E402
from usvg_studio.svgio import parse, stats, viewbox  # noqa: E402

VEXT = (".mp4", ".mov", ".webm", ".gif", ".avi")


def fragmentation(svg: str, long_side: int = 512):
    _, _, vw, vh = viewbox(parse(svg))
    s = long_side / max(vw, vh)
    w, h = max(8, round(vw * s)), max(8, round(vh * s))
    ids, n = label_map(svg, w, h)
    cov = np.sort(coverage(ids, n))[::-1]
    total = w * h
    visible = int((cov > 0).sum())
    tiny = float((cov[cov > 0] < 0.0005 * total).mean()) if visible else 0.0
    cum = np.cumsum(cov) / max(1, cov.sum())
    n90 = int(np.searchsorted(cum, 0.9) + 1) if visible else 0
    return dict(n_elements=n, visible=visible, tiny_share=round(tiny, 3), elems_for_90pct=n90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("svgs")
    ap.add_argument("--videos")
    ap.add_argument("--out", default="probe.csv")
    ap.add_argument("--work-size", type=int, default=512)
    args = ap.parse_args()
    rows = []
    for f in sorted(Path(args.svgs).glob("*.svg")):
        svg = f.read_text(encoding="utf-8")
        row = {"file": f.name, **fragmentation(svg, args.work_size), "kb": round(stats(svg).bytes / 1024, 1)}
        vid = None
        if args.videos:
            stem = f.name.split(".")[0]
            cands = [p for p in Path(args.videos).glob(stem + "*") if p.suffix.lower() in VEXT]
            vid = cands[0] if cands else None
        if vid:
            frames, fps = load_video(str(vid), 49)
            res = animate(svg, frames, fps, AnimateOptions(work_size=args.work_size))
            rec = render_frames(svg, res)
            ref = res.frames  # driving frames after resizing + first-frame alignment
            scores = [psnr(a, b) for a, b in zip(rec[1:], ref[1:])]
            moving = res.group_of >= 0
            row.update(video=vid.name, groups=len(res.user_transforms),
                       moving_elements=int(moving.sum()),
                       recon_psnr=round(float(np.mean(scores)), 2) if scores else None,
                       notes=" | ".join(res.notes))
        rows.append(row)
        print(row, flush=True)
    if rows:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        n90 = [r["elems_for_90pct"] for r in rows]
        print(f"\nmedian elements for 90% coverage: {np.median(n90):.0f}  (gate: <= 200)")
        ps = [r["recon_psnr"] for r in rows if r.get("recon_psnr") is not None]
        if ps:
            print(f"mean reconstruction PSNR: {np.mean(ps):.2f} dB  (gate: >= 24)")


if __name__ == "__main__":
    main()
