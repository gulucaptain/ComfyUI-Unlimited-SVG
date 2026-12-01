"""No-GPU demo: animate a synthetic SVG from a synthetic driving video.

    python scripts/demo_synthetic.py examples/
"""
import sys
from pathlib import Path

import cv2

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "tests")]

from scene import SCENE, H, W, make_frames  # noqa: E402

from usvg_studio.animate import AnimateOptions, animate, psnr, render_frames, save_gif  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else "examples")
out.mkdir(parents=True, exist_ok=True)
frames = make_frames()
vw = cv2.VideoWriter(str(out / "synthetic_drive.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 12, (W, H))
for f in frames:
    vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
vw.release()
(out / "synthetic_scene.svg").write_text(SCENE, encoding="utf-8")
res = animate(SCENE, frames, 12, AnimateOptions(work_size=400))
(out / "synthetic_animated.svg").write_text(res.svg, encoding="utf-8")
rec = render_frames(SCENE, res, (W, H))
save_gif(rec, str(out / "synthetic_animated_preview.gif"), res.fps)
print("\n".join(res.notes))
print("groups per element:", res.group_of.tolist())
print("mean PSNR vs driving video: %.1f dB" % (sum(psnr(a, b) for a, b in zip(rec[1:], frames[1:])) / (len(rec) - 1)))
