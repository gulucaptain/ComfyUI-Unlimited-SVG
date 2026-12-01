"""Image-to-video drivers. The animation step only needs *some* video whose first
frame matches the source image; plug in any model here.

* ``VideoFileDriver``   - use a video you already have (e.g. from your own I2V model).
* ``CommandDriver``     - call an external script: ``{cmd} --image IN --prompt P --out OUT``.
                          Easiest way to hook in an in-house model living in another env.
* ``DiffusersI2V``      - generic diffusers image-to-video pipeline (e.g. Wan2.x I2V,
                          CogVideoX-I2V). UNTESTED here: no GPU in the build sandbox.
"""
from __future__ import annotations

import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from .flow import load_video, to_rgb_array


class Driver:
    def __call__(self, image: Image.Image, prompt: str) -> Tuple[List[np.ndarray], float]:  # pragma: no cover
        raise NotImplementedError


class VideoFileDriver(Driver):
    def __init__(self, path: str, max_frames: Optional[int] = None):
        self.path, self.max_frames = path, max_frames

    def __call__(self, image, prompt=""):
        return load_video(self.path, self.max_frames)


class CommandDriver(Driver):
    def __init__(self, command: str, fps: float = 16.0, timeout: int = 3600):
        self.command, self.fps, self.timeout = command, fps, timeout

    def __call__(self, image, prompt=""):
        with tempfile.TemporaryDirectory() as d:
            inp, out = Path(d) / "in.png", Path(d) / "out.mp4"
            image.convert("RGB").save(inp)
            cmd = (shlex.split(self.command) + ["--image", str(inp), "--prompt", prompt, "--out", str(out)])
            subprocess.run(cmd, check=True, timeout=self.timeout)
            frames, fps = load_video(str(out))
            return frames, fps or self.fps


class DiffusersI2V(Driver):
    """Generic diffusers I2V wrapper. Pipelines differ in argument names; the
    common ones (image, prompt, num_frames, guidance_scale, height, width) are
    passed and the output's ``.frames[0]`` is used."""

    def __init__(self, model_id: str, num_frames: int = 49, fps: float = 16.0, height: Optional[int] = None,
                 width: Optional[int] = None, steps: int = 30, guidance_scale: float = 5.0,
                 dtype: str = "bfloat16", device: str = "cuda", **pipe_kwargs):
        import torch
        from diffusers import DiffusionPipeline

        self.pipe = DiffusionPipeline.from_pretrained(model_id, torch_dtype=getattr(torch, dtype), **pipe_kwargs)
        self.pipe.to(device)
        self.kw = dict(num_frames=num_frames, num_inference_steps=steps, guidance_scale=guidance_scale)
        if height and width:
            self.kw.update(height=height, width=width)
        self.fps = fps

    def __call__(self, image, prompt=""):
        out = self.pipe(image=image.convert("RGB"), prompt=prompt, **self.kw)
        frames = [to_rgb_array(f) for f in out.frames[0]]
        return frames, self.fps
