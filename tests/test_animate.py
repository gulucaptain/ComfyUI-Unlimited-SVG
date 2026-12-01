import numpy as np
from scene import GT_GROUPS, H, SCENE, W, gt_transforms, make_frames

from usvg_studio.animate import AnimateOptions, animate, psnr, render_frames
from usvg_studio.animate.smil import frame_svg
from usvg_studio.svgio import parse
from usvg_studio.render import render_rgb


def test_frame_svg_identity_at_t0():
    a = render_rgb(SCENE, W, H)
    b = render_rgb(frame_svg(SCENE, GT_GROUPS, gt_transforms(), 0), W, H)
    assert psnr(a, b) > 45


def test_animation_recovers_groups_and_motion():
    frames = make_frames()
    res = animate(SCENE, frames, fps=12, opts=AnimateOptions(work_size=400, align=False))
    g = res.group_of
    assert g[0] == -1 and g[1] == -1, f"static elements should stay static: {g}"
    assert g[2] >= 0 and g[2] == g[3], f"ball and highlight should move together: {g}"
    assert g[4] >= 0 and g[4] != g[2], f"triangle is its own group: {g}"
    rec = render_frames(SCENE, res, (W, H))
    scores = [psnr(a, b) for a, b in zip(rec[1:], frames[1:])]
    assert np.mean(scores) > 30 and min(scores) > 26, scores
    gt = gt_transforms()
    for g_est, g_gt, c in ((g[2], 0, np.array([100.0, 70.0])), (g[4], 1, np.array([250.0, 170.0]))):
        est, ref = res.user_transforms[g_est], gt[g_gt]
        err = [np.linalg.norm(est[t][:, :2] @ c + est[t][:, 2] - (ref[t][:, :2] @ c + ref[t][:, 2]))
               for t in range(len(ref))]
        assert max(err) < 2.0, err  # pixels on a 400x300 canvas

    # the SMIL document is valid XML with one wrapper per moving run
    root = parse(res.svg)
    wrappers = [e for e in root.iter() if isinstance(e.tag, str) and e.get("data-motion-group") is not None]
    assert len(wrappers) == 2
    anims = [e for e in root.iter() if isinstance(e.tag, str) and e.tag.endswith("animateTransform")]
    assert {a.get("type") for a in anims} >= {"translate", "rotate"}
    for a in anims:
        assert len(a.get("values").split(";")) == len(a.get("keyTimes").split(";"))


def test_alignment_handles_shifted_video():
    import cv2

    frames = make_frames()
    M = np.float32([[1.03, 0, -5], [0, 1.03, 4]])  # I2V-style zoom + shift
    shifted = [cv2.warpAffine(f, M, (W, H), borderMode=cv2.BORDER_REPLICATE) for f in frames]
    res = animate(SCENE, shifted, fps=12, opts=AnimateOptions(work_size=400, align=True))
    assert res.group_of[2] >= 0 and res.group_of[2] == res.group_of[3]
    assert res.group_of[0] == -1


def test_ecc_fallback_without_template_mask(monkeypatch):
    import cv2

    monkeypatch.delattr(cv2, "findTransformECCWithMask", raising=False)
    frames = make_frames()
    res = animate(SCENE, frames, fps=12, opts=AnimateOptions(work_size=400, align=False))
    rec = render_frames(SCENE, res, (W, H))
    assert np.mean([psnr(a, b) for a, b in zip(rec[1:], frames[1:])]) > 27
