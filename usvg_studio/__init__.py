"""Unlimited-SVG Studio: tooling around baidu/Unlimited-SVG (image -> SVG -> animated SVG)."""
from .backends import GenConfig, HFBackend, VLLMBackend, make_backend
from .preprocess import prepare
from .vectorize import VectorizeOptions, VectorizeResult, postprocess, vectorize

__all__ = ["GenConfig", "HFBackend", "VLLMBackend", "make_backend", "prepare", "VectorizeOptions",
           "VectorizeResult", "postprocess", "vectorize"]
__version__ = "0.1.0"
