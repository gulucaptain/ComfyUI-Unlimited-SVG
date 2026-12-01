"""End-to-end with a fake model backend (no GPU): vectorize -> ComfyUI nodes -> CLI."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scene import H, SCENE, W, make_frames

from usvg_studio.backends import Backend, GenResult
from usvg_studio.svgio import stats

ROOT = Path(__file__).resolve().parents[1]


class FakeBackend(Backend):
    """Returns the SVG a perfect model would draw on the padded 2048 canvas."""

    name = "fake"

    def __init__(self, truncate: bool = False):
        self.truncate = truncate
        self.seen = None

    def generate(self, image, cfg):
        self.seen = image
        # scene is 400x300 -> padded: scale 5.12, y offset 256 (2048 - 1536) / 2
        raw = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048">'
               '<rect width="2048" height="2048" fill="#7f7f7f"/>'
               '<g transform="translate(0 256) scale(5.12)">' + SCENE.split(">", 1)[1].rsplit("</svg>", 1)[0] +
               '</g></svg>')
        if self.truncate:
            raw = raw[: raw.rfind("<polygon")] + '<polygon points="1 2'
        return GenResult(raw=raw, seconds=0.01, n_tokens=1234)


def scene_png(alpha=False) -> Image.Image:
    from usvg_studio.render import render_rgba

    arr = render_rgba(SCENE, W, H, background="#ffffff")
    im = Image.fromarray(arr)
    if alpha:
        a = np.full((H, W), 255, np.uint8)
        a[:, :40] = 0
        im.putalpha(Image.fromarray(a))
    return im


def test_vectorize_with_fake_model_crops_padding():
    from usvg_studio.backends import GenConfig
    from usvg_studio.render import render_rgb
    from usvg_studio.vectorize import VectorizeOptions, vectorize

    be = FakeBackend()
    r = vectorize(scene_png(), be, GenConfig(), VectorizeOptions())
    assert be.seen.size == (2048, 2048)
    out = render_rgb(r.svg, W, H)
    ref = render_rgb(SCENE, W, H)
    assert np.abs(out.astype(int) - ref.astype(int)).mean() < 2.0  # padding cropped exactly
    r2 = vectorize(scene_png(), FakeBackend(truncate=True), GenConfig(), VectorizeOptions())
    assert r2.truncated and stats(r2.svg).tags.get("polygon") is None


def _load_nodes():
    pkg = ROOT / "comfyui" / "ComfyUI-Unlimited-SVG"
    spec = importlib.util.spec_from_file_location("usvg_nodes_pkg", pkg / "__init__.py",
                                                  submodule_search_locations=[str(pkg)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["usvg_nodes_pkg"] = mod
    spec.loader.exec_module(mod)
    return sys.modules["usvg_nodes_pkg.nodes"]


def test_comfyui_nodes(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    nodes = _load_nodes()
    assert set(nodes.NODE_CLASS_MAPPINGS) == set(nodes.NODE_DISPLAY_NAME_MAPPINGS)
    for cls in nodes.NODE_CLASS_MAPPINGS.values():
        assert "required" in cls.INPUT_TYPES() and hasattr(cls, cls.FUNCTION)

    img = torch.from_numpy(np.array(scene_png())[..., :3].astype(np.float32) / 255)[None]
    mask = torch.zeros(1, H, W)
    mask[:, :, :40] = 1.0  # ComfyUI MASK: 1 = transparent
    svgs, preview, info = nodes.UnlimitedSVGVectorize().run(FakeBackend(), img, 0.0, 30000, True, False, 0, mask)
    assert len(svgs) == 1 and preview.shape == (1, H, W, 3) and "tokens=1234" in info[0]
    (rendered,) = nodes.UnlimitedSVGRender().run(svgs[0], 0, 0, "#ffffff")
    assert rendered.shape == (1, H, W, 3)

    monkeypatch.chdir(tmp_path)
    ui = nodes.UnlimitedSVGSave().save(svgs[0], "usvg/test")
    assert Path(ui["ui"]["text"][0]).exists()

    frames = torch.from_numpy(np.stack(make_frames()).astype(np.float32) / 255)
    anim, prev, info = nodes.UnlimitedSVGAnimate().run(SCENE, frames, 12.0, "pingpong", 49, 1, 400, 1.5, False)
    assert "animateTransform" in anim and prev.shape[0] == frames.shape[0] and "moving group" in info


def test_cli_vectorize_and_animate(tmp_path, monkeypatch):
    import cv2

    from usvg_studio import backends, cli

    monkeypatch.setattr(backends, "make_backend", lambda *a, **k: FakeBackend())
    png = tmp_path / "scene.png"
    scene_png().save(png)
    svg_out = tmp_path / "scene.svg"
    cli.main(["vectorize", str(png), "-o", str(svg_out)])
    assert stats(svg_out.read_text()).n_drawables == 6  # gray pad rect + 5 scene elements

    vid = tmp_path / "drive.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 12, (W, H))
    for f in make_frames():
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()
    anim = tmp_path / "anim.svg"
    gif = tmp_path / "prev.gif"
    cli.main(["animate", str(svg_out), "-o", str(anim), "--video", str(vid), "--work-size", "400",
              "--gif", str(gif)])
    assert "animateTransform" in anim.read_text() and gif.stat().st_size > 1000
