"""Node definitions. IMAGE tensors are float [B,H,W,C] in 0..1 (ComfyUI convention);
MASK tensors from LoadImage are 1 where the source pixel was transparent."""
from __future__ import annotations

import os
import time

import numpy as np
import torch
from PIL import Image

from usvg_studio.animate import AnimateOptions, animate, render_frames
from usvg_studio.backends import GenConfig, make_backend
from usvg_studio.render import render_rgb
from usvg_studio.vectorize import VectorizeOptions, vectorize

CATEGORY = "Unlimited-SVG"
_HF_CACHE = {}


def _to_pil(img: torch.Tensor, mask: torch.Tensor = None) -> Image.Image:
    arr = (img.detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
    pil = Image.fromarray(arr[..., :3])
    if mask is not None:
        m = mask.detach().cpu().numpy()
        if m.shape == arr.shape[:2] and m.max() > 0:
            alpha = ((1.0 - m.clip(0, 1)) * 255).astype(np.uint8)
            pil = pil.convert("RGBA")
            pil.putalpha(Image.fromarray(alpha))
    return pil


def _to_tensor(frames) -> torch.Tensor:
    return torch.from_numpy(np.stack(frames).astype(np.float32) / 255.0)


class UnlimitedSVGBackend:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "backend": (["vllm", "hf"], {"default": "vllm"}),
            "vllm_url": ("STRING", {"default": "http://127.0.0.1:10000/v1"}),
            "served_model_name": ("STRING", {"default": "Unlimited-SVG"}),
            "hf_model": ("STRING", {"default": "baidu/Unlimited-SVG"}),
        }}

    RETURN_TYPES = ("USVG_BACKEND",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, backend, vllm_url, served_model_name, hf_model):
        if backend == "vllm":
            return (make_backend("vllm", base_url=vllm_url, model=served_model_name),)
        if hf_model not in _HF_CACHE:  # the HF model is ~6 GB; load once per process
            _HF_CACHE[hf_model] = make_backend("hf", model_name=hf_model)
        return (_HF_CACHE[hf_model],)


class UnlimitedSVGVectorize:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "backend": ("USVG_BACKEND",),
                "image": ("IMAGE",),
                "temperature": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.5, "step": 0.05,
                                          "tooltip": "0 for CAD/diagrams/charts; 0.5-0.8 for photos"}),
                "max_new_tokens": ("INT", {"default": 30000, "min": 512, "max": 32000, "step": 512}),
                "keep_transparency": ("BOOLEAN", {"default": True}),
                "remove_background": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 31 - 1}),
            },
            "optional": {"mask": ("MASK",)},
        }

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("svg", "preview", "info")
    OUTPUT_IS_LIST = (True, False, True)
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, backend, image, temperature, max_new_tokens, keep_transparency, remove_background, seed,
            mask=None):
        svgs, previews, infos = [], [], []
        cfg = GenConfig(temperature=temperature, max_new_tokens=max_new_tokens,
                        seed=seed if temperature > 0 else None)
        opts = VectorizeOptions(keep_transparency=keep_transparency, remove_background=remove_background)
        for b in range(image.shape[0]):
            m = None if mask is None else mask[min(b, mask.shape[0] - 1)]
            pil = _to_pil(image[b], m)
            r = vectorize(pil, backend, cfg, opts)
            st = r.stats()
            svgs.append(r.svg)
            previews.append(render_rgb(r.svg, pil.width, pil.height))
            infos.append(f"{r.seconds:.1f}s, tokens={r.n_tokens}, truncated={r.truncated}, "
                         f"elements={st.n_drawables} (paths {st.n_paths}, text {st.n_text}), "
                         f"{st.bytes / 1024:.0f} KB. " + "; ".join(r.notes))
        return (svgs, _to_tensor(previews), infos)


class UnlimitedSVGRender:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "svg": ("STRING", {"forceInput": True}),
            "width": ("INT", {"default": 0, "min": 0, "max": 8192, "tooltip": "0 = SVG size"}),
            "height": ("INT", {"default": 0, "min": 0, "max": 8192}),
            "background": ("STRING", {"default": "#ffffff"}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, svg, width, height, background):
        arr = render_rgb(svg, width or None, height or None, background=background or "#ffffff")
        return (_to_tensor([arr]),)


class UnlimitedSVGSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "svg": ("STRING", {"forceInput": True}),
            "filename_prefix": ("STRING", {"default": "usvg/svg"}),
        }}

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def save(self, svg, filename_prefix):
        try:
            import folder_paths

            out_dir = folder_paths.get_output_directory()
        except ImportError:  # outside ComfyUI
            out_dir = os.path.abspath("output")
        path = os.path.join(out_dir, f"{filename_prefix}_{time.strftime('%Y%m%d-%H%M%S')}_{abs(hash(svg)) % 10**6:06d}.svg")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(svg)
        return {"ui": {"text": [path]}}


class UnlimitedSVGAnimate:
    """Drive an SVG with a video (e.g. the output of a Wan / CogVideoX I2V node
    fed with the same source image). Produces an SMIL-animated SVG."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "svg": ("STRING", {"forceInput": True}),
            "frames": ("IMAGE",),
            "fps": ("FLOAT", {"default": 16.0, "min": 1.0, "max": 60.0}),
            "loop": (["pingpong", "loop"], {"default": "pingpong"}),
            "max_frames": ("INT", {"default": 49, "min": 2, "max": 500}),
            "frame_stride": ("INT", {"default": 1, "min": 1, "max": 8}),
            "work_size": ("INT", {"default": 512, "min": 128, "max": 2048, "step": 64}),
            "merge_px": ("FLOAT", {"default": 1.5, "min": 0.1, "max": 20.0, "step": 0.1,
                                   "tooltip": "higher = fewer, larger motion groups"}),
            "align_first_frame": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("animated_svg", "preview_frames", "info")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, svg, frames, fps, loop, max_frames, frame_stride, work_size, merge_px, align_first_frame):
        arr = (frames.detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
        opts = AnimateOptions(work_size=work_size, max_frames=max_frames, frame_stride=frame_stride,
                              merge_px=merge_px, align=align_first_frame, loop=loop)
        res = animate(svg, list(arr), fps, opts)
        prev = render_frames(svg, res)
        return (res.svg, _to_tensor(prev), "; ".join(res.notes))


NODE_CLASS_MAPPINGS = {
    "UnlimitedSVGBackend": UnlimitedSVGBackend,
    "UnlimitedSVGVectorize": UnlimitedSVGVectorize,
    "UnlimitedSVGRender": UnlimitedSVGRender,
    "UnlimitedSVGSave": UnlimitedSVGSave,
    "UnlimitedSVGAnimate": UnlimitedSVGAnimate,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "UnlimitedSVGBackend": "Unlimited-SVG Backend",
    "UnlimitedSVGVectorize": "Unlimited-SVG Image → SVG",
    "UnlimitedSVGRender": "SVG → Image",
    "UnlimitedSVGSave": "Save SVG",
    "UnlimitedSVGAnimate": "Animate SVG from Video",
}
