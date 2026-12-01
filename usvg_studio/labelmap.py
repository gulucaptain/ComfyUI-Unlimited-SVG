"""Element-id label maps: which SVG element is visible at each pixel.

Every drawable element is recoloured with a unique opaque colour (its index+1
encoded as 24-bit RGB) and the document is rendered without anti-aliasing.
This gives, per pixel, the top-most visible element. It is the basis for
background detection, transparency restore and motion tracking.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np

from .render import render_rgba
from .svgio import clone, iter_drawables, local, parse, tostring

_PAINT_KEYS = ("fill", "stroke")


def _style_dict(style: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for decl in style.split(";"):
        if ":" in decl:
            k, v = decl.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def _style_str(d: Dict[str, str]) -> str:
    return ";".join(f"{k}:{v}" for k, v in d.items())


def _effective(el, key: str):
    """Nearest declared value of a presentation property (attr or inline style)."""
    node = el
    while node is not None and isinstance(node.tag, str):
        st = _style_dict(node.get("style", ""))
        if key in st:
            return st[key]
        if node.get(key) is not None:
            return node.get(key)
        node = node.getparent()
    return None


def _id_color(i: int) -> str:
    v = i + 1
    return f"#{(v >> 16) & 255:02x}{(v >> 8) & 255:02x}{v & 255:02x}"


def label_svg(svg: str) -> Tuple[str, int]:
    """Return a recoloured copy of ``svg`` and the number of labelled elements."""
    root = clone(parse(svg))
    # neutralise anything that blends colours
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        for attr in ("opacity", "fill-opacity", "stroke-opacity", "filter", "mask"):
            el.attrib.pop(attr, None)
        if "style" in el.attrib:
            st = _style_dict(el.get("style"))
            for k in ("opacity", "fill-opacity", "stroke-opacity", "filter", "mask", "mix-blend-mode"):
                st.pop(k, None)
            el.set("style", _style_str(st))
    els = list(iter_drawables(root))
    for i, el in enumerate(els):
        color = _id_color(i)
        fill = _effective(el, "fill")
        stroke = _effective(el, "stroke")
        tag = local(el.tag)
        has_fill = tag not in ("line",) and (fill is None or fill.strip() != "none")
        has_stroke = stroke is not None and stroke.strip() != "none"
        st = _style_dict(el.get("style", ""))
        st["fill"] = color if has_fill else "none"
        st["stroke"] = color if has_stroke else "none"
        st["opacity"] = "1"
        el.set("style", _style_str(st))
        for k in _PAINT_KEYS:
            el.attrib.pop(k, None)
    # drop <style> blocks so class rules cannot recolour labels
    for st_el in [e for e in root.iter() if local(e.tag) == "style"]:
        st_el.getparent().remove(st_el)
    return tostring(root), len(els)


def label_map(svg: str, width: int, height: int) -> Tuple[np.ndarray, int]:
    """HxW int32 map: -1 background, otherwise index into iter_drawables order."""
    lsvg, n = label_svg(svg)
    rgba = render_rgba(lsvg, width, height, crisp=True).astype(np.int64)
    ids = (rgba[..., 0] << 16) + (rgba[..., 1] << 8) + rgba[..., 2] - 1
    ids[rgba[..., 3] < 128] = -1
    ids[ids >= n] = -1  # stray colours from any residual blending
    return ids.astype(np.int32), n


def coverage(ids: np.ndarray, n: int) -> np.ndarray:
    """Visible pixel count per element."""
    valid = ids[ids >= 0]
    return np.bincount(valid, minlength=n)[:n]


def _parse_color(c: str):
    if not c:
        return None
    c = c.strip().lower()
    named = {"white": (255, 255, 255), "black": (0, 0, 0), "gray": (128, 128, 128), "grey": (128, 128, 128)}
    if c in named:
        return named[c]
    m = re.fullmatch(r"#([0-9a-f]{6})", c)
    if m:
        v = int(m.group(1), 16)
        return (v >> 16 & 255, v >> 8 & 255, v & 255)
    m = re.fullmatch(r"#([0-9a-f]{3})", c)
    if m:
        return tuple(int(ch * 2, 16) for ch in m.group(1))
    m = re.fullmatch(r"rgb\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", c)
    if m:
        return tuple(int(x) for x in m.groups())
    return None


def find_background(svg: str, width: int, height: int, max_lookahead: int = 4,
                    min_extent: float = 0.95) -> List[int]:
    """Indices of leading elements that act as a full-canvas backdrop.

    An element qualifies if it is among the first ``max_lookahead`` drawables,
    would cover >= ``min_extent`` of the canvas on its own, and has a flat fill.
    """
    root = parse(svg)
    els = list(iter_drawables(root))
    out: List[int] = []
    for i, el in enumerate(els[:max_lookahead]):
        fill = _effective(el, "fill")
        if fill is None or _parse_color(fill) is None:
            continue
        # render the element alone to measure its footprint
        solo = clone(root)
        solo_els = list(iter_drawables(solo))
        for j, other in enumerate(solo_els):
            if j != i:
                other.getparent().remove(other)
        sid, _ = label_map(tostring(solo), max(32, width // 4), max(32, height // 4))
        if (sid >= 0).mean() >= min_extent:
            out.append(i)
    return out


def remove_elements(svg: str, indices: List[int]) -> str:
    root = parse(svg)
    els = list(iter_drawables(root))
    for i in sorted(set(indices), reverse=True):
        if 0 <= i < len(els):
            els[i].getparent().remove(els[i])
    return tostring(root)


def restore_transparency(svg: str, alpha: np.ndarray, min_transparent_share: float = 0.9) -> Tuple[str, int]:
    """Make the SVG transparent where the source PNG was transparent.

    1. remove full-canvas backdrop elements;
    2. remove elements whose visible pixels lie >= ``min_transparent_share``
       inside the source's fully transparent region (the white fill the model
       drew where alpha was 0).
    """
    h, w = alpha.shape
    bg = find_background(svg, w, h)
    svg = remove_elements(svg, bg)
    ids, n = label_map(svg, w, h)
    transparent = alpha < 16
    total = coverage(ids, n)
    inside = np.bincount(ids[(ids >= 0) & transparent], minlength=n)[:n]
    drop = [i for i in range(n) if total[i] > 0 and inside[i] / total[i] >= min_transparent_share]
    return remove_elements(svg, drop), len(bg) + len(drop)
