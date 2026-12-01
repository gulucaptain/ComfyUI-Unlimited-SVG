"""Template for plugging an in-house image-to-video model into usvg.

usvg calls:  python scripts/i2v_template.py --image IN.png --prompt "..." --out OUT.mp4
Replace generate() with your model. Keep the first frame as close to the input
image as possible (no crop/zoom) -- usvg aligns small offsets automatically.
"""
import argparse

import cv2
import numpy as np
from PIL import Image


def generate(image: Image.Image, prompt: str, num_frames: int = 49):
    """Return a list of HxWx3 uint8 RGB frames. Placeholder: slow zoom-in."""
    arr = np.array(image.convert("RGB"))
    h, w = arr.shape[:2]
    frames = []
    for t in range(num_frames):
        s = 1 + 0.08 * t / (num_frames - 1)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, s)
        frames.append(cv2.warpAffine(arr, M, (w, h), borderMode=cv2.BORDER_REPLICATE))
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=16)
    a = ap.parse_args()
    frames = generate(Image.open(a.image), a.prompt)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
    for f in frames:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()


if __name__ == "__main__":
    main()
