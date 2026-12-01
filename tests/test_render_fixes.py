"""Regressions found in stage-2 calibration on real Unlimited-SVG output (2026-12-01)."""
import numpy as np
import pytest

from usvg_studio.render import _sans_family, render_rgba
from usvg_studio.svgio import dedupe_ids

# shape of the real failure: the model named both a gradient and a <g> wrapper "plate"
DUP_ID = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="100" height="100">
  <defs><radialGradient id="plate"><stop offset="0" stop-color="#d00"/><stop offset="1" stop-color="#a00"/></radialGradient></defs>
  <g id="plate"><circle cx="50" cy="50" r="40" fill="url(#plate)"/></g>
</svg>"""


def test_dedupe_ids_keeps_first_like_browsers():
    fixed, n = dedupe_ids(DUP_ID)
    assert n == 1 and 'id="plate__dup2"' in fixed
    px = render_rgba(fixed, 100, 100)[50, 50]
    assert px[3] == 255 and px[0] > 150 and px[1] < 60  # red disc, not empty


def test_dedupe_ids_noop_without_duplicates():
    svg = '<svg xmlns="http://www.w3.org/2000/svg"><rect id="a"/><rect id="b"/></svg>'
    assert dedupe_ids(svg) == (svg, 0)


@pytest.mark.skipif(_sans_family() is None, reason="no fontconfig sans-serif family on this machine")
def test_arial_text_renders_without_arial():
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="200" height="60">'
           '<text x="10" y="45" font-family="Arial, Helvetica, sans-serif" font-size="40" fill="#000">Wi-Fi</text></svg>')
    a = render_rgba(svg, 200, 60)
    assert (a[..., 3] > 128).sum() > 200  # glyphs were drawn
