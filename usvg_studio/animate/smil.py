"""Write per-group transforms into the SVG as SMIL animation (or static frames).

SMIL ``animateTransform`` is used rather than CSS because it plays in every
browser, keeps working when the viewBox does not start at 0,0, and imports
into Lottie Creator as keyframes. Elements are never reordered: consecutive
siblings that share a motion group are wrapped in one ``<g>``, so paint order
is preserved exactly.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
from lxml import etree

from ..svgio import DRAWABLE, NON_RENDERED, SVG_NS, ctm, iter_drawables, local, parse, tostring, viewbox


def pixel_to_user(svg: str, width: int, height: int) -> np.ndarray:
    """3x3 matrix mapping label-map pixel coords to SVG user units."""
    root = parse(svg)
    vx, vy, vw, vh = viewbox(root)
    return np.array([[vw / width, 0, vx], [0, vh / height, vy], [0, 0, 1]], np.float64)


def to_user(transforms: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Conjugate pixel-space (T,2,3) transforms into user space."""
    Si = np.linalg.inv(S)
    out = []
    for M in transforms:
        M3 = np.vstack([M, [0, 0, 1]])
        out.append((S @ M3 @ Si)[:2])
    return np.stack(out)


def local_transforms(user_tr: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Express root-user-space transforms in the frame of a parent with CTM ``P``."""
    Pi = np.linalg.inv(P)
    return np.stack([(Pi @ np.vstack([M, [0, 0, 1]]) @ P)[:2] for M in user_tr])


def decompose(M: np.ndarray):
    """Similarity -> (tx, ty, angle_deg, scale). Exact for M = t + s R(angle)."""
    a, b = M[0, 0], M[1, 0]
    return float(M[0, 2]), float(M[1, 2]), math.degrees(math.atan2(b, a)), float(math.hypot(a, b))


def _rdp_keep(times: np.ndarray, vals: np.ndarray, tol: np.ndarray) -> List[int]:
    """Ramer-Douglas-Peucker keyframe reduction on a multi-channel curve."""
    keep = {0, len(times) - 1}
    stack = [(0, len(times) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        w = (times[a + 1:b] - times[a]) / max(times[b] - times[a], 1e-9)
        interp = vals[a] + w[:, None] * (vals[b] - vals[a])
        err = np.max(np.abs(interp - vals[a + 1:b]) / tol, axis=1)
        k = int(np.argmax(err))
        if err[k] > 1.0:
            m = a + 1 + k
            keep.add(m)
            stack += [(a, m), (m, b)]
    return sorted(keep)


def _fmt(x: float) -> str:
    s = f"{x:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _animations(params: np.ndarray, duration: float, tol_px: float) -> List[etree._Element]:
    """params (T,4) = tx, ty, angle, scale. Returns animateTransform elements."""
    T = len(params)
    times = np.linspace(0, 1, T)
    tol = np.array([tol_px, tol_px, 0.25, 0.002])
    idx = _rdp_keep(times, params, tol)
    kt = ";".join(_fmt(times[i]) for i in idx)
    common = dict(attributeName="transform", attributeType="XML", dur=f"{duration:.3f}s",
                  repeatCount="indefinite", additive="sum", calcMode="linear", keyTimes=kt)
    out = []
    specs = [("translate", lambda p: f"{_fmt(p[0])} {_fmt(p[1])}"),
             ("rotate", lambda p: _fmt(p[2])),
             ("scale", lambda p: _fmt(p[3]))]
    for kind, f in specs:
        col = {"translate": [0, 1], "rotate": [2], "scale": [3]}[kind]
        rest = {"translate": 0.0, "rotate": 0.0, "scale": 1.0}[kind]
        if np.all(np.abs(params[:, col] - rest) < tol[col]):
            continue  # this channel never moves
        el = etree.Element(f"{{{SVG_NS}}}animateTransform", type=kind, values=";".join(f(params[i]) for i in idx),
                           **common)
        out.append(el)
    return out


def _label_children(parent, index_of, group_of) -> List[Optional[int]]:
    """Group label for each child: int (wrap-able unit), None (leave alone / recurse)."""
    labels: List[Optional[int]] = []
    for ch in parent:
        name = local(ch.tag)
        if not name or name in NON_RENDERED:
            labels.append(None)
        elif name in DRAWABLE:
            labels.append(int(group_of[index_of[ch]]) if ch in index_of else None)
        else:
            desc = {int(group_of[index_of[d]]) for d in ch.iter() if d in index_of}
            labels.append(desc.pop() if len(desc) == 1 else None)
    return labels


def _wrap(parent, index_of, group_of, make_wrapper):
    labels = _label_children(parent, index_of, group_of)
    children = list(parent)
    for ch, lab in zip(children, labels):
        if lab is None and local(ch.tag) not in NON_RENDERED and local(ch.tag) not in DRAWABLE:
            _wrap(ch, index_of, group_of, make_wrapper)  # mixed container: recurse
    i = 0
    while i < len(children):
        lab = labels[i]
        if lab is None or lab < 0:
            i += 1
            continue
        j = i
        while j + 1 < len(children) and labels[j + 1] == lab:
            j += 1
        wrapper = make_wrapper(lab, parent)
        if wrapper is not None:
            pos = list(parent).index(children[i])
            parent.insert(pos, wrapper)
            for ch in children[i:j + 1]:
                wrapper.append(ch)  # lxml moves the node
        i = j + 1


def _index(root):
    return {el: k for k, el in enumerate(iter_drawables(root))}


def animate_svg(svg: str, group_of: np.ndarray, user_transforms: Dict[int, np.ndarray], fps: float,
                loop: str = "pingpong", tol_px: Optional[float] = None) -> str:
    """Return ``svg`` with SMIL animation for every moving group.

    ``loop='pingpong'`` plays forward then backward so the loop is seamless.
    """
    root = parse(svg)
    vx, vy, vw, vh = viewbox(root)
    tol = tol_px if tol_px is not None else 0.002 * max(vw, vh)
    cache: Dict[tuple, List[etree._Element]] = {}

    def anims_for(lab, parent):
        P = ctm(parent)
        key = (lab, tuple(np.round(P.ravel(), 9)))
        if key not in cache:
            tr = local_transforms(user_transforms[lab], P)
            params = np.array([decompose(M) for M in tr])
            params[:, 2] = np.unwrap(np.radians(params[:, 2])) * 180 / math.pi
            if loop == "pingpong" and len(params) > 2:
                params = np.concatenate([params, params[-2:0:-1]])
            scale = math.sqrt(abs(np.linalg.det(P[:2, :2]))) or 1.0
            cache[key] = _animations(params, len(params) / fps, tol / scale)
        return cache[key]

    def make_wrapper(lab, parent):
        if lab not in user_transforms:
            return None
        anims = anims_for(lab, parent)
        if not anims:
            return None
        w = etree.Element(f"{{{SVG_NS}}}g", {"data-motion-group": str(lab)})
        for a in anims:
            w.append(_copy(a))
        return w

    _wrap(root, _index(root), group_of, make_wrapper)
    return tostring(root)


def _copy(el):
    return etree.fromstring(etree.tostring(el))


def frame_svg(svg: str, group_of: np.ndarray, user_transforms: Dict[int, np.ndarray], t: int) -> str:
    """Static SVG of frame ``t`` (for previews, GIF export and evaluation)."""
    root = parse(svg)

    def make_wrapper(lab, parent):
        if lab not in user_transforms:
            return None
        M = local_transforms(user_transforms[lab][t:t + 1], ctm(parent))[0]
        return etree.Element(f"{{{SVG_NS}}}g", transform="matrix(" + " ".join(
            _fmt(v) for v in (M[0, 0], M[1, 0], M[0, 1], M[1, 1], M[0, 2], M[1, 2])) + ")")

    _wrap(root, _index(root), group_of, make_wrapper)
    return tostring(root)
