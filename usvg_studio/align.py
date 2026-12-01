"""Alignment and transparency metrics between a source image and its SVG render.

Used to calibrate post-processing against real model output (scripts/check_alignment.py):
  * ``phase_shift``  -- global translation (dy, dx) via phase correlation; catches offset errors.
  * ``edge_chamfer`` -- median two-way distance between Canny edge maps; catches scale
    errors that phase correlation cannot see (a uniformly scaled image has no single shift).
  * ``alpha_report`` -- for RGBA sources: does the SVG stay transparent where the PNG was?
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


def _gray(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    return a if a.ndim == 2 else a[..., :3] @ np.array([0.299, 0.587, 0.114])


def phase_shift(ref: np.ndarray, moving: np.ndarray, upsample: int = 10) -> Tuple[float, float]:
    """(dy, dx) that ``moving`` is displaced by relative to ``ref``, in pixels."""
    from skimage.registration import phase_cross_correlation

    shift, _, _ = phase_cross_correlation(_gray(ref), _gray(moving), upsample_factor=upsample)
    # skimage returns the shift that registers moving onto ref, i.e. minus the displacement
    return float(-shift[0]), float(-shift[1])


def edge_chamfer(ref: np.ndarray, moving: np.ndarray, sigma: float = 2.0) -> Optional[float]:
    """Median distance (px) from each edge pixel to the nearest edge in the other image, both ways.

    None if either image has no edges.
    """
    from scipy.ndimage import distance_transform_edt
    from skimage.feature import canny

    ea = canny(_gray(ref) / 255.0, sigma=sigma)
    eb = canny(_gray(moving) / 255.0, sigma=sigma)
    if not ea.any() or not eb.any():
        return None
    da = distance_transform_edt(~ea)  # distance to nearest ref edge
    db = distance_transform_edt(~eb)
    return float(np.median(np.concatenate([db[ea], da[eb]])))


@dataclass
class AlphaReport:
    transparent_share: float  # share of source pixels with alpha < 16
    leak_on_dark: float  # share of those pixels that render bright (>200) on a black backdrop = "white box"
    alpha_iou: float  # IoU of (src alpha >= 128) and (svg alpha >= 128)


def alpha_report(src_alpha: np.ndarray, svg_rgba_on_black: np.ndarray, svg_alpha: np.ndarray) -> AlphaReport:
    transparent = src_alpha < 16
    bright = _gray(svg_rgba_on_black) > 200
    leak = float(bright[transparent].mean()) if transparent.any() else 0.0
    a, b = src_alpha >= 128, svg_alpha >= 128
    union = (a | b).sum()
    iou = float((a & b).sum() / union) if union else 1.0
    return AlphaReport(transparent_share=float(transparent.mean()), leak_on_dark=leak, alpha_iou=iou)
