import numpy as np
from PIL import Image, ImageOps

from usvg_studio.labelmap import coverage, find_background, label_map, restore_transparency
from usvg_studio.preprocess import PAD_COLOR, pad_geometry, prepare
from usvg_studio.render import render_rgba
from usvg_studio.svgio import dedupe_repeats, extract_svg, stats, unpad, viewbox, parse
from usvg_studio.vectorize import VectorizeOptions, postprocess


def test_pad_geometry_matches_pil():
    for w, h in [(300, 200), (200, 300), (512, 512), (1000, 37), (37, 1000)]:
        im = Image.new("RGB", (w, h), (255, 0, 0))
        padded = np.array(ImageOps.pad(im, (2048, 2048), color=PAD_COLOR))
        g = pad_geometry(w, h)
        red = np.all(padded == (255, 0, 0), axis=-1)
        ys, xs = np.nonzero(red)
        # interior of the pasted region must be red and lie within the computed box
        assert abs(xs.min() - g.x0) <= 1 and abs(ys.min() - g.y0) <= 1
        assert abs(xs.max() + 1 - (g.x0 + g.w)) <= 1 and abs(ys.max() + 1 - (g.y0 + g.h)) <= 1


def test_prepare_keeps_alpha_and_flattens_to_white():
    im = Image.new("RGBA", (40, 20), (0, 0, 0, 0))
    p = prepare(im)
    assert p.image.size == (2048, 2048) and p.alpha is not None and p.alpha.max() == 0
    arr = np.array(p.image)
    assert tuple(arr[1024, 1024]) == (255, 255, 255)  # transparent -> white
    assert tuple(arr[5, 5]) == PAD_COLOR  # padding is gray


def test_extract_truncated_and_repeats():
    raw = 'xx<svg viewBox="0 0 2048 2048"><rect width="10" height="10"/>' + '<path d="M0 0L1 1"/>' * 5 + '<path d="M3'
    ex = extract_svg(raw)
    assert ex.truncated and ex.repaired
    svg, removed = dedupe_repeats(ex.svg)
    assert removed == 3 and stats(svg).n_paths == 2


def test_unpad_maps_canvas_to_original_frame():
    pad = pad_geometry(400, 200)  # wide image -> vertical padding
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024"><rect x="0" y="256" width="1024" height="512" fill="red"/></svg>'
    out = unpad(svg, pad)
    vx, vy, vw, vh = viewbox(parse(out))
    assert (round(vx), round(vy), round(vw), round(vh)) == (0, 256, 1024, 512)
    rgba = render_rgba(out, 400, 200)
    assert (rgba[..., 0] > 200).mean() > 0.97  # red fills the whole original frame


def test_label_map_and_background():
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="100" height="100">'
           '<rect width="100" height="100" fill="#ffffff" opacity="0.5"/>'
           '<g fill="none" stroke="blue" stroke-width="10"><circle cx="50" cy="50" r="20"/></g>'
           '<rect x="80" y="80" width="10" height="10" fill="url(#missing)"/></svg>')
    ids, n = label_map(svg, 100, 100)
    assert n == 3
    cov = coverage(ids, n)
    assert cov[0] > 5000 and cov[1] > 500 and cov[2] > 50
    assert ids[50, 50] == 0  # inside the unfilled ring we see the backdrop
    assert ids[50, 30] == 1  # on the ring
    assert find_background(svg, 100, 100) == [0]


def test_restore_transparency_drops_white_fill_over_alpha():
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="100" height="100">'
           '<rect width="100" height="100" fill="#fff"/>'
           '<rect x="0" y="0" width="30" height="100" fill="#fefefe"/>'
           '<circle cx="65" cy="50" r="20" fill="#f00"/></svg>')
    alpha = np.full((100, 100), 255, np.uint8)
    alpha[:, :35] = 0
    out, k = restore_transparency(svg, alpha)
    assert k == 2
    s = stats(out)
    assert s.n_drawables == 1 and s.tags == {"circle": 1}


def test_postprocess_end_to_end():
    raw = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048">'
           '<rect width="2048" height="2048" fill="#7f7f7f"/>'
           '<rect x="0" y="512" width="2048" height="1024" fill="#00ff00"/>'
           '<circle cx="1024.123456" cy="1024" r="200" fill="#123456"/></svg>')
    pad = pad_geometry(800, 400)
    svg, truncated, notes = postprocess(raw, pad, None, VectorizeOptions())
    assert not truncated and stats(svg).n_drawables == 3  # default keeps everything
    assert "1024.12" in svg and "1024.123" not in svg
    # remove_background drops both full-frame backdrops (gray padding + green field)
    svg, _, _ = postprocess(raw, pad, None, VectorizeOptions(remove_background=True))
    assert stats(svg).tags == {"circle": 1}
