"""image -> clean SVG, end to end."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from PIL import Image

from .backends import Backend, GenConfig
from .labelmap import find_background, remove_elements, restore_transparency
from .preprocess import PadInfo, prepare
from .svgio import dedupe_ids, dedupe_repeats, extract_svg, round_numbers, stats, unpad


@dataclass
class VectorizeOptions:
    crop_padding: bool = True  # map the SVG back to the original image frame
    keep_transparency: bool = True  # for RGBA inputs, drop backdrop + fill drawn over alpha=0
    remove_background: bool = False  # also drop a full-canvas backdrop for opaque inputs
    dedupe: bool = True  # drop degenerate repeated siblings
    round_decimals: Optional[int] = 2  # None = keep model precision


@dataclass
class VectorizeResult:
    svg: str
    raw: str
    seconds: float
    n_tokens: Optional[int]
    truncated: bool
    pad: PadInfo
    notes: List[str] = field(default_factory=list)

    def stats(self):
        return stats(self.svg)


def postprocess(raw: str, pad: PadInfo, alpha=None, opts: VectorizeOptions = VectorizeOptions()):
    ex = extract_svg(raw)
    svg, notes = ex.svg, list(ex.notes)
    svg, k = dedupe_ids(svg)  # always: duplicate ids make renderers disagree (see dedupe_ids)
    if k:
        notes.append(f"renamed {k} duplicate id(s)")
    if opts.dedupe:
        svg, k = dedupe_repeats(svg)
        if k:
            notes.append(f"removed {k} repeated element(s)")
    if opts.crop_padding:
        svg = unpad(svg, pad)
    if alpha is not None and opts.keep_transparency and opts.crop_padding:
        svg, k = restore_transparency(svg, alpha)
        notes.append(f"transparency: removed {k} backdrop element(s)")
    elif opts.remove_background:
        bg = find_background(svg, pad.orig_w, pad.orig_h)
        svg = remove_elements(svg, bg)
        if bg:
            notes.append(f"removed {len(bg)} backdrop element(s)")
    if opts.round_decimals is not None:
        svg = round_numbers(svg, opts.round_decimals)
    return svg, ex.truncated, notes


def vectorize(image: Image.Image, backend: Backend, cfg: GenConfig = GenConfig(),
              opts: VectorizeOptions = VectorizeOptions()) -> VectorizeResult:
    prep = prepare(image)
    res = backend.generate(prep.image, cfg)
    svg, truncated, notes = postprocess(res.raw, prep.pad, prep.alpha, opts)
    return VectorizeResult(svg=svg, raw=res.raw, seconds=res.seconds, n_tokens=res.n_tokens,
                           truncated=truncated, pad=prep.pad, notes=notes)
