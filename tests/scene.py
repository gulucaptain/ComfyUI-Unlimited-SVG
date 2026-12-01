"""Synthetic scene with known motion, used by the tests and the demo script."""
import math

import numpy as np

from usvg_studio.animate.smil import frame_svg, pixel_to_user, to_user
from usvg_studio.render import render_rgb

SCENE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 300" width="400" height="300">
<defs>
 <radialGradient id="ball" cx="0.35" cy="0.35" r="0.8"><stop offset="0" stop-color="#ffb199"/><stop offset="1" stop-color="#b8321f"/></radialGradient>
 <linearGradient id="tri" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#9ec5ff"/><stop offset="1" stop-color="#1d3557"/></linearGradient>
 <linearGradient id="sky" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#fdf6e3"/><stop offset="1" stop-color="#e3d8c0"/></linearGradient>
</defs>
<rect x="0" y="0" width="400" height="300" fill="url(#sky)"/>
<rect x="20" y="215" width="360" height="70" fill="#7a9e7e" stroke="#40624a" stroke-width="4"/>
<g transform="translate(100 70)">
  <circle cx="0" cy="0" r="32" fill="url(#ball)"/>
  <ellipse cx="-10" cy="-11" rx="9" ry="6" fill="#ffffff"/>
</g>
<polygon points="250,110 305,200 195,200" fill="url(#tri)" stroke="#0b1d33" stroke-width="3"/>
</svg>"""

W, H, T = 400, 300, 20


def gt_transforms():
    """Pixel-space (== user space here) ground-truth similarity per moving group."""
    ball, tri = [], []
    cx, cy = 250.0, 170.0
    for t in range(T):
        s = t / (T - 1)
        ball.append(np.array([[1, 0, 110 * s], [0, 1, -45 * math.sin(math.pi * s)]], float))
        a = math.radians(35 * s)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        c = np.array([cx, cy])
        tri.append(np.hstack([R, (c - R @ c)[:, None]]))
    return {0: np.stack(ball), 1: np.stack(tri)}


GT_GROUPS = np.array([-1, -1, 0, 0, 1])  # bg, ground, ball, highlight, triangle


def make_frames():
    tr = gt_transforms()
    return [render_rgb(frame_svg(SCENE, GT_GROUPS, tr, t), W, H) for t in range(T)]
