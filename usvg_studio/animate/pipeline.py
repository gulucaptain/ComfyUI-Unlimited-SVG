"""SVG + driving video -> animated SVG.

    raster image --Unlimited-SVG--> SVG --+
    raster image --I2V model------> video-+--> label map -> point tracks -> motion groups -> SMIL

Everything below works on the *clean* SVG (padding already cropped) so that
SVG user space lines up with the original image pixels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
from PIL import Image

from ..labelmap import label_map
from ..render import render_rgb
from ..svgio import parse, viewbox
from .flow import align_to_reference, compute_flows, resize_frames, step, to_rgb_array, track_points
from .motion import estimate_motion, sample_seeds
from .smil import animate_svg, frame_svg, pixel_to_user, to_user


@dataclass
class AnimateOptions:
    work_size: int = 512  # long side of the analysis resolution
    max_frames: int = 49
    frame_stride: int = 1
    points_per_element: int = 64
    merge_px: float = 1.5  # in work-resolution pixels
    static_px: float = 0.75
    min_points: int = 6
    smooth_window: int = 3
    align: bool = True  # ECC-align the video's first frame to the rendered SVG
    refine: bool = True  # photometric (ECC) refinement of each group's track
    loop: str = "pingpong"  # or "loop"


@dataclass
class AnimateResult:
    svg: str  # animated SVG (SMIL)
    group_of: np.ndarray
    user_transforms: Dict[int, np.ndarray]
    fps: float
    work_size: tuple
    n_elements: int
    notes: List[str] = field(default_factory=list)
    frames: List[np.ndarray] = field(default_factory=list, repr=False)  # aligned work-res driving frames

    def frame(self, base_svg: str, t: int) -> str:
        return frame_svg(base_svg, self.group_of, self.user_transforms, t)


def _work_size(svg: str, long_side: int):
    _, _, vw, vh = viewbox(parse(svg))
    s = long_side / max(vw, vh)
    return max(8, round(vw * s)), max(8, round(vh * s))


def animate(svg: str, frames: Sequence, fps: float, opts: AnimateOptions = AnimateOptions()) -> AnimateResult:
    notes: List[str] = []
    w, h = _work_size(svg, opts.work_size)
    frames = [to_rgb_array(f) for f in frames][:: max(1, opts.frame_stride)][: opts.max_frames]
    fps = fps / max(1, opts.frame_stride)
    if len(frames) < 2:
        raise ValueError("need at least 2 frames")
    frames = resize_frames(frames, (w, h))
    reference = render_rgb(svg, w, h)
    if opts.align:
        frames = align_to_reference(frames, reference)
    ids, n = label_map(svg, w, h)
    seeds, owner = sample_seeds(ids, n, opts.points_per_element)
    if len(seeds) == 0:
        raise ValueError("SVG has no visible elements")
    flows = compute_flows(frames)
    traj, valid = track_points(frames, seeds, flows=flows)
    lost = 1 - valid[-1].mean()
    notes.append(f"{n} elements, {len(seeds)} tracked points, {lost:.0%} lost by the last frame")
    mot = estimate_motion(ids, n, traj, valid, owner, merge_px=opts.merge_px, static_px=opts.static_px,
                          min_points=opts.min_points, smooth_window=opts.smooth_window,
                          flows=flows, step_fn=step,
                          grays=[cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames] if opts.refine else None)
    S = pixel_to_user(svg, w, h)
    user = {g: to_user(tr, S) for g, tr in mot.transforms.items()}
    moving = int((mot.group_of >= 0).sum())
    notes.append(f"{len(user)} moving group(s) covering {moving}/{n} elements")
    occluded = int((mot.n_points == 0).sum())
    if occluded:
        notes.append(f"{occluded} element(s) fully hidden in frame 0 stay static")
    out = animate_svg(svg, mot.group_of, user, fps, loop=opts.loop)
    return AnimateResult(svg=out, group_of=mot.group_of, user_transforms=user, fps=fps, work_size=(w, h),
                         n_elements=n, notes=notes, frames=list(frames))


def render_frames(base_svg: str, res: AnimateResult, size: Optional[tuple] = None) -> List[np.ndarray]:
    w, h = size or res.work_size
    T = len(next(iter(res.user_transforms.values()))) if res.user_transforms else 1
    return [render_rgb(frame_svg(base_svg, res.group_of, res.user_transforms, t), w, h) for t in range(T)]


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def save_gif(frames: Sequence[np.ndarray], path: str, fps: float) -> None:
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)
