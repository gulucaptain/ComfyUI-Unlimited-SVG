"""Command line: ``usvg vectorize | animate | pipeline``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image


def _backend(args):
    from .backends import make_backend

    if args.backend == "vllm":
        return make_backend("vllm", base_url=args.url, model=args.served_name)
    return make_backend("hf", model_name=args.model)


def _add_backend_args(p):
    p.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--url", default="http://127.0.0.1:10000/v1", help="vLLM OpenAI endpoint")
    p.add_argument("--served-name", default="Unlimited-SVG")
    p.add_argument("--model", default="baidu/Unlimited-SVG", help="HF repo id (hf backend)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-new-tokens", type=int, default=30000)
    p.add_argument("--keep-padding", action="store_true", help="do not crop to the original frame")
    p.add_argument("--remove-background", action="store_true")
    p.add_argument("--no-transparency", action="store_true", help="keep the white fill of transparent inputs")


def _vectorize(args, image_path: str):
    from .backends import GenConfig
    from .vectorize import VectorizeOptions, vectorize

    cfg = GenConfig(temperature=args.temperature, max_new_tokens=args.max_new_tokens,
                    on_text=(lambda s: print(s, end="", file=sys.stderr)) if args.stream else None)
    opts = VectorizeOptions(crop_padding=not args.keep_padding, keep_transparency=not args.no_transparency,
                            remove_background=args.remove_background)
    with Image.open(image_path) as im:
        im.load()
        return vectorize(im, _backend(args), cfg, opts)


def _animate(args, svg: str, image_path: str = None):
    from .animate import AnimateOptions, animate, render_frames, save_gif
    from .animate.i2v import CommandDriver, VideoFileDriver

    if args.video:
        frames, fps = VideoFileDriver(args.video, args.max_frames)(None)
    elif args.i2v_cmd:
        with Image.open(image_path) as im:
            frames, fps = CommandDriver(args.i2v_cmd)(im.convert("RGB"), args.prompt)
    else:
        raise SystemExit("need --video or --i2v-cmd")
    if args.fps:
        fps = args.fps
    opts = AnimateOptions(work_size=args.work_size, max_frames=args.max_frames, frame_stride=args.stride,
                          loop=args.loop, align=not args.no_align)
    res = animate(svg, frames, fps, opts)
    if args.gif:
        save_gif(render_frames(svg, res), args.gif, res.fps)
    return res


def _add_anim_args(p):
    p.add_argument("--video", help="driving video whose first frame matches the image")
    p.add_argument("--i2v-cmd", help="external I2V command; called as CMD --image IN --prompt P --out OUT.mp4")
    p.add_argument("--prompt", default="", help="motion prompt for --i2v-cmd")
    p.add_argument("--fps", type=float)
    p.add_argument("--max-frames", type=int, default=49)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--work-size", type=int, default=512)
    p.add_argument("--loop", choices=["pingpong", "loop"], default="pingpong")
    p.add_argument("--no-align", action="store_true")
    p.add_argument("--gif", help="also write a GIF preview")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usvg", description="Unlimited-SVG studio")
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("vectorize", help="image -> SVG")
    v.add_argument("image")
    v.add_argument("-o", "--out", required=True)
    v.add_argument("--raw-out", help="also save the raw model text")
    v.add_argument("--stream", action="store_true", help="print tokens to stderr as they arrive")
    _add_backend_args(v)

    a = sub.add_parser("animate", help="SVG + driving video -> animated SVG")
    a.add_argument("svg")
    a.add_argument("-o", "--out", required=True)
    a.add_argument("--image", help="source image (needed with --i2v-cmd)")
    _add_anim_args(a)

    p = sub.add_parser("pipeline", help="image -> SVG -> animated SVG")
    p.add_argument("image")
    p.add_argument("-o", "--out", required=True, help="animated SVG path")
    p.add_argument("--svg-out", help="also save the static SVG")
    p.add_argument("--stream", action="store_true")
    _add_backend_args(p)
    _add_anim_args(p)

    args = ap.parse_args(argv)
    if args.cmd == "vectorize":
        r = _vectorize(args, args.image)
        Path(args.out).write_text(r.svg, encoding="utf-8")
        if args.raw_out:
            Path(args.raw_out).write_text(r.raw, encoding="utf-8")
        print(json.dumps({"seconds": round(r.seconds, 2), "tokens": r.n_tokens, "truncated": r.truncated,
                          "notes": r.notes, **r.stats().__dict__}, ensure_ascii=False))
    elif args.cmd == "animate":
        svg = Path(args.svg).read_text(encoding="utf-8")
        res = _animate(args, svg, args.image)
        Path(args.out).write_text(res.svg, encoding="utf-8")
        print(json.dumps({"fps": res.fps, "groups": len(res.user_transforms), "notes": res.notes}, ensure_ascii=False))
    else:
        r = _vectorize(args, args.image)
        if args.svg_out:
            Path(args.svg_out).write_text(r.svg, encoding="utf-8")
        res = _animate(args, r.svg, args.image)
        Path(args.out).write_text(res.svg, encoding="utf-8")
        print(json.dumps({"vectorize_s": round(r.seconds, 2), "notes": r.notes + res.notes}, ensure_ascii=False))


if __name__ == "__main__":
    main()
