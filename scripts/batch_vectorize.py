"""Day 0-2 diagnostic: run Unlimited-SVG over a folder and log per-image metrics.

    python scripts/batch_vectorize.py IMAGES_DIR OUT_DIR --backend vllm --temps 0 0.3 0.7

Writes OUT_DIR/<stem>.t<temp>.svg, the raw text, and OUT_DIR/results.csv with:
time, tokens, truncated, parse ok, element counts, bytes, and SSIM/PSNR of the
render against the input (on the original frame, white background).
"""
from __future__ import annotations

import argparse
import csv
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from usvg_studio.backends import GenConfig, make_backend  # noqa: E402
from usvg_studio.preprocess import flatten_alpha  # noqa: E402
from usvg_studio.render import render_rgb  # noqa: E402
from usvg_studio.vectorize import VectorizeOptions, vectorize  # noqa: E402

EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def ssim_psnr(a: np.ndarray, b: np.ndarray):
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    return (float(structural_similarity(a, b, channel_axis=2, data_range=255)),
            float(peak_signal_noise_ratio(a, b, data_range=255)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("out")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--url", default="http://127.0.0.1:10000/v1")
    ap.add_argument("--temps", type=float, nargs="+", default=[0.0])
    ap.add_argument("--max-new-tokens", type=int, default=30000)
    ap.add_argument("--eval-size", type=int, default=512, help="long side for SSIM/PSNR")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    be = make_backend(args.backend, **({"base_url": args.url} if args.backend == "vllm" else {}))
    files = sorted(p for p in Path(args.images).rglob("*") if p.suffix.lower() in EXTS)
    fields = ["file", "category", "temp", "ok", "error", "seconds", "tokens", "truncated", "n_drawables",
              "n_paths", "n_primitives", "n_text", "n_groups", "kb", "ssim", "psnr", "notes"]
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for f in files:
            for temp in args.temps:
                row = {"file": str(f.relative_to(args.images)), "category": f.parent.name, "temp": temp}
                try:
                    with Image.open(f) as im:
                        im.load()
                        r = vectorize(im, be, GenConfig(temperature=temp, max_new_tokens=args.max_new_tokens),
                                      VectorizeOptions(keep_transparency=False))
                        src = flatten_alpha(im)
                    stem = f"{f.stem}.t{temp:g}"
                    (out / f"{stem}.svg").write_text(r.svg, encoding="utf-8")
                    (out / f"{stem}.raw.txt").write_text(r.raw, encoding="utf-8")
                    s = args.eval_size / max(src.size)
                    size = (max(8, round(src.width * s)), max(8, round(src.height * s)))
                    ref = np.array(src.resize(size, Image.Resampling.LANCZOS))
                    ssim, psnr = ssim_psnr(ref, render_rgb(r.svg, *size))
                    st = r.stats()
                    row.update(ok=1, seconds=round(r.seconds, 2), tokens=r.n_tokens, truncated=int(r.truncated),
                               n_drawables=st.n_drawables, n_paths=st.n_paths, n_primitives=st.n_primitives,
                               n_text=st.n_text, n_groups=st.n_groups, kb=round(st.bytes / 1024, 1),
                               ssim=round(ssim, 4), psnr=round(psnr, 2), notes=" | ".join(r.notes))
                except Exception as e:  # keep going; failures are data
                    row.update(ok=0, error=f"{type(e).__name__}: {e}")
                    traceback.print_exc()
                w.writerow(row)
                fh.flush()
                print(row, flush=True)


if __name__ == "__main__":
    main()
