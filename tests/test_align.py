import numpy as np
import pytest

pytest.importorskip("skimage")

from usvg_studio.align import alpha_report, edge_chamfer, phase_shift  # noqa: E402


def _scene(h=200, w=300, dy=0, dx=0, scale=1.0):
    img = np.full((h, w, 3), 255, np.uint8)
    cy, cx = h / 2 + dy, w / 2 + dx
    yy, xx = np.mgrid[:h, :w]
    img[((yy - cy) / scale) ** 2 + ((xx - cx) / scale) ** 2 < 40 ** 2] = (200, 30, 30)
    img[(abs(yy - cy - 50 * scale) < 10 * scale) & (abs(xx - cx) < 100 * scale)] = (20, 60, 160)
    return img


def test_phase_shift_recovers_known_offset():
    dy, dx = phase_shift(_scene(), _scene(dy=3, dx=-2))
    assert abs(dy - 3) < 0.3 and abs(dx + 2) < 0.3


def test_phase_shift_zero_for_identical():
    dy, dx = phase_shift(_scene(), _scene())
    assert abs(dy) < 0.1 and abs(dx) < 0.1


def test_chamfer_sees_scale_error():
    same = edge_chamfer(_scene(), _scene())
    scaled = edge_chamfer(_scene(), _scene(scale=1.1))
    assert same is not None and same < 0.5
    assert scaled is not None and scaled > 1.5


def test_alpha_report_flags_white_box():
    src_alpha = np.zeros((10, 10), np.uint8)
    src_alpha[3:7, 3:7] = 255
    white_box = np.full((10, 10, 3), 255, np.uint8)  # svg painted the transparent area white
    rep = alpha_report(src_alpha, white_box, np.full((10, 10), 255, np.uint8))
    assert rep.leak_on_dark == 1.0 and rep.alpha_iou < 0.2
    clean = np.zeros((10, 10, 3), np.uint8)
    clean[3:7, 3:7] = 255
    rep = alpha_report(src_alpha, clean, src_alpha)
    assert rep.leak_on_dark == 0.0 and rep.alpha_iou == 1.0
