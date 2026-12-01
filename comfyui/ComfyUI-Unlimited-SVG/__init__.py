"""ComfyUI nodes for baidu/Unlimited-SVG: image -> SVG -> animated SVG.

Install: clone the whole repository into ``ComfyUI/custom_nodes/`` (the repo-root __init__.py
loads this package), or ``pip install -e`` the repo and symlink this folder there.
"""
import os
import sys

# allow running straight from the repo checkout without pip install
_repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if os.path.isdir(os.path.join(_repo, "usvg_studio")) and _repo not in sys.path:
    sys.path.insert(0, _repo)

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
