"""ComfyUI entry point when this whole repo is cloned into ComfyUI/custom_nodes/ (or installed by
ComfyUI-Manager). The node definitions live in comfyui/ComfyUI-Unlimited-SVG/; this file only
loads that package and re-exports its mappings. Not used by the Python package (usvg_studio).
"""
import importlib.util
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)  # make usvg_studio importable without pip install

_pkg_dir = os.path.join(_here, "comfyui", "ComfyUI-Unlimited-SVG")
_name = "usvg_comfyui_nodes"
if _name in sys.modules:
    _mod = sys.modules[_name]
else:
    _spec = importlib.util.spec_from_file_location(
        _name, os.path.join(_pkg_dir, "__init__.py"), submodule_search_locations=[_pkg_dir])
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_name] = _mod
    _spec.loader.exec_module(_mod)

NODE_CLASS_MAPPINGS = _mod.NODE_CLASS_MAPPINGS
NODE_DISPLAY_NAME_MAPPINGS = _mod.NODE_DISPLAY_NAME_MAPPINGS
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
