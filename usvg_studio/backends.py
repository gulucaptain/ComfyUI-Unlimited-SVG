"""Model backends. Both take a *prepared* 2048x2048 RGB image and return raw text.

* ``HFBackend``   - in-process Transformers, mirrors the official ``infer_hf.py``
                    (needs transformers==4.46.3, CUDA, BF16 GPU).
* ``VLLMBackend`` - OpenAI-compatible client for a ``vllm serve baidu/Unlimited-SVG``
                    server, mirrors the official ``infer_vllm.py``. Recommended for
                    ComfyUI / web apps because it keeps the pinned model
                    dependencies out of the host environment.
"""
from __future__ import annotations

import base64
import io
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from PIL import Image

PROMPT = "<image> SVG:"
DEFAULT_MAX_TOKENS = 30000


@dataclass
class GenConfig:
    temperature: float = 0.0  # 0 = greedy, as in the official scripts
    max_new_tokens: int = DEFAULT_MAX_TOKENS
    top_p: float = 1.0
    seed: Optional[int] = None
    on_text: Optional[Callable[[str], None]] = field(default=None, repr=False)  # streaming callback


@dataclass
class GenResult:
    raw: str
    seconds: float
    n_tokens: Optional[int] = None


class Backend:
    name = "base"

    def generate(self, image: Image.Image, cfg: GenConfig) -> GenResult:  # pragma: no cover
        raise NotImplementedError


class HFBackend(Backend):
    name = "hf"

    def __init__(self, model_name: str = "baidu/Unlimited-SVG", device: str = "cuda"):
        import torch
        from huggingface_hub import snapshot_download
        from safetensors import safe_open
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer

        path = snapshot_download(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        options = {"low_cpu_mem_usage": True}
        weights = list(Path(path).glob("model*.safetensors"))
        if len(weights) == 1:  # same workaround as the official script
            with safe_open(weights[0], framework="pt", device="cpu") as shard:
                if shard.metadata() is None:
                    options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}
        self.model = AutoModel.from_pretrained(
            path, trust_remote_code=True, use_safetensors=True, torch_dtype=torch.bfloat16,
            attn_implementation="eager", **options,
        ).eval().to(device)
        self._orig_generate = self.model.generate
        self._cfg = GenConfig()
        self.model.generate = self._generate  # infer() calls self.generate internally
        self._torch = torch

    def _generate(self, *args, **kwargs):
        cfg = self._cfg
        kwargs.pop("temperature", None)
        kwargs.update(max_new_tokens=cfg.max_new_tokens, no_repeat_ngram_size=0, repetition_penalty=1)
        if cfg.temperature > 0:
            kwargs.update(do_sample=True, temperature=cfg.temperature, top_p=cfg.top_p)
        else:
            kwargs.update(do_sample=False)
        if cfg.on_text is not None:
            from transformers import TextStreamer

            cb = cfg.on_text

            class _CB(TextStreamer):
                def on_finalized_text(self, text, stream_end=False):
                    cb(text)

            kwargs["streamer"] = _CB(self.tokenizer, skip_prompt=True, skip_special_tokens=False)
        out = self._orig_generate(*args, **kwargs)
        self._last_tokens = int(out.shape[-1] - args[0].shape[-1]) if args else None
        return out

    def generate(self, image: Image.Image, cfg: GenConfig) -> GenResult:
        self._cfg = cfg
        self._last_tokens = None
        if cfg.seed is not None:
            self._torch.manual_seed(cfg.seed)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "input.png"
            image.save(p)
            t0 = time.time()
            with self._torch.inference_mode():
                raw = self.model.infer(self.tokenizer, prompt=PROMPT, image_file=str(p), output_path=d,
                                       base_size=image.width, image_size=image.width, crop_mode=False,
                                       eval_mode=True)
        return GenResult(raw=raw, seconds=time.time() - t0, n_tokens=self._last_tokens)


class VLLMBackend(Backend):
    name = "vllm"

    def __init__(self, base_url: str = "http://127.0.0.1:10000/v1", model: str = "Unlimited-SVG",
                 api_key: str = "EMPTY", timeout: float = 6000):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model

    def generate(self, image: Image.Image, cfg: GenConfig) -> GenResult:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        extra = {"top_k": 0, "repetition_penalty": 1}
        if cfg.seed is not None:
            extra["seed"] = cfg.seed
        t0 = time.time()
        parts, n = [], 0
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": PROMPT},
            ]}],
            temperature=cfg.temperature, top_p=cfg.top_p, max_tokens=cfg.max_new_tokens, stream=True,
            extra_body=extra,
        )
        with stream:
            for chunk in stream:
                if chunk.choices:
                    piece = chunk.choices[0].delta.content or ""
                    if piece:
                        parts.append(piece)
                        n += 1
                        if cfg.on_text:
                            cfg.on_text(piece)
        return GenResult(raw="".join(parts), seconds=time.time() - t0, n_tokens=n or None)


def make_backend(kind: str = "vllm", **kwargs) -> Backend:
    if kind == "hf":
        return HFBackend(**kwargs)
    if kind == "vllm":
        return VLLMBackend(**kwargs)
    raise ValueError(f"unknown backend {kind!r}")
