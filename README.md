<h1 align="center">Unlimited-SVG for ComfyUI</h1>

<p align="center">
  <a href="README.md"><img alt="English" src="https://img.shields.io/badge/lang-English-blue"></a>
  <a href="README_zh.md"><img alt="简体中文" src="https://img.shields.io/badge/lang-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-lightgrey"></a>
  &nbsp;
  <a href="https://huggingface.co/baidu/Unlimited-SVG"><img alt="Hugging Face model" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-baidu%2FUnlimited--SVG-yellow"></a>
  <a href="https://github.com/baidu/Unlimited-SVG"><img alt="Upstream model repo" src="https://img.shields.io/badge/GitHub-baidu%2FUnlimited--SVG-181717?logo=github"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

<p align="center"><b>Turn icons, logos and flat illustrations into small, editable SVG — inside ComfyUI, on your own GPU.</b><br>
Nodes and tooling around Baidu's open <a href="https://huggingface.co/baidu/Unlimited-SVG">Unlimited-SVG</a> model (image → SVG, MIT).</p>

<p align="center"><img src="examples/real/hero_row.png" width="720" alt="PNG in, editable SVG out"></p>

<p align="center"><sub>Each pair: input PNG (left) and the unedited Unlimited-SVG output rendered back (right), on a checkerboard to show
transparency. Inputs are public-domain Tango icons (<a href="examples/real/SOURCES.md">sources</a>); full-size comparisons in
<a href="examples/real/">examples/real/</a>.</sub></p>

## What this adds on top of the official inference script

- **ComfyUI nodes**: `Backend` (vLLM server or in-process) → `Image → SVG` → `Save SVG` / `SVG → Image`, plus `Animate SVG from Video`.
- **Output in your image's frame**: the model draws on a padded 2048² square; we map it back to the original size and aspect ratio.
- **Transparent PNGs stay transparent**: connect `LoadImage`'s `MASK` and the backdrop the model paints behind
  transparent areas is removed (no white box on dark backgrounds).
- **Repairs**: truncated output is closed cleanly, degenerate repeats are dropped, duplicate ids that make
  renderers disagree are renamed, coordinates are rounded.
- **SVG → animated SVG** (experimental): drive the SVG with a video from any image-to-video model and get a
  browser-playable SMIL animation that stays editable.

## Quick start (ComfyUI)

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/gulucaptain/ComfyUI-Unlimited-SVG.git
pip install -r ComfyUI-Unlimited-SVG/requirements.txt
```

Restart ComfyUI, then drag in [comfyui/workflows/unlimited_svg_vectorize.json](comfyui/workflows/unlimited_svg_vectorize.json)
and pick a backend in the `Unlimited-SVG Backend` node:

| backend | setup | speed (H200, one icon) | GPU memory |
|---|---|---|---|
| `vllm` (recommended) | run the official vLLM server once ([below](#run-the-model-server)) | ~1–4 s | ~17 GB with `--gpu-memory-utilization 0.12` on H200 |
| `hf` | `pip install -r requirements-hf.txt` (**pins transformers 4.46.3**, may break other node packs) | ~10 s | ~13 GB |

### Nodes (category `Unlimited-SVG`)

| node | does |
|---|---|
| Unlimited-SVG Backend | vLLM URL, or load the HF model in-process |
| Unlimited-SVG Image → SVG | `IMAGE` (+ optional `MASK` from `LoadImage` to keep transparency) → SVG string, preview image, info |
| SVG → Image | render an SVG |
| Save SVG | write to ComfyUI's output folder |
| Animate SVG from Video | SVG + frames (e.g. from an I2V node or `LoadVideo`) → animated SVG + preview frames |

## Good at / not good at

Works best on **icons, logos, UI and flat illustrations**. Scanned posters, photos and heavily textured art often
fail: the model can loop until the token limit, misread stylized lettering, or drop large shapes. The node's
`info` output reports truncation. For photos, a temperature of 0.5–0.8 helps more than greedy decoding.

## Run the model server

The model needs x86-64 Linux and an NVIDIA GPU with BF16 (official requirement). Running it as a **vLLM server**
keeps ComfyUI free of the official `transformers==4.46.3` pin. Commands follow the official README:

```bash
uv venv .venv-svg-vllm --python 3.12
uv pip install --python .venv-svg-vllm/bin/python vllm==0.33.0 torch==2.14.0 nvidia-cudnn-cu13==9.24.0.43 openai==3.60.0 pillow==13.0.0
# Required by the official README: set vLLM's DeepSeek-OCR processor to 2048×2048 without tiling
# (see "Set the server image processor" there).
.venv-svg-vllm/bin/vllm serve baidu/Unlimited-SVG --served-model-name Unlimited-SVG --trust-remote-code \
  --no-enable-prefix-caching --mm-processor-cache-gb 0 --limit-mm-per-prompt '{"image":1}' \
  --max-model-len 32768 --max-num-seqs 4 --gpu-memory-utilization 0.12 --host 127.0.0.1 --port 10000
```

- `--gpu-memory-utilization` is a share of the **whole card**, reserved at startup. Weights take ~6.3 GB (3B
  parameters; "0.5B" is the per-token active count of this MoE, not its size) and the rest becomes KV cache.
  4 requests × 32k tokens need only ~7.5 GB of KV, so 0.12 is enough on a 141 GB H200; use ~0.7 on a 24 GB card.
- The pinned vLLM/torch are CUDA 13 builds. On data-center GPUs whose driver only supports CUDA 12.x, NVIDIA's
  user-space forward-compatibility library [cuda_compat](https://developer.download.nvidia.com/compute/cuda/redist/cuda_compat/)
  works: unpack it and put it on the vLLM process's `LD_LIBRARY_PATH`. Also set `VLLM_USE_FLASHINFER_SAMPLER=0`
  so vLLM does not try to JIT-compile FlashInfer's sampler.

## Other ways to use it

### Install as a Python package

```bash
git clone https://github.com/gulucaptain/ComfyUI-Unlimited-SVG.git && cd ComfyUI-Unlimited-SVG
pip install -e ".[vllm-client,app,eval,dev]"     # add ",hf" for the in-process backend
```

### CLI

```bash
# image → SVG (greedy by default; for photos try --temperature 0.6)
usvg vectorize logo.png -o logo.svg --url http://GPU_HOST:10000/v1 --stream

# SVG + driving video → animated SVG (the video's first frame should match the image;
# small shifts/scales are aligned automatically)
usvg animate logo.svg --video drive.mp4 -o logo_animated.svg --gif preview.gif

# all in one: image → SVG → your own I2V script makes the video → animation
usvg pipeline logo.png -o logo_animated.svg --svg-out logo.svg \
     --i2v-cmd "python scripts/i2v_template.py" --prompt "the character waves"
```

`--i2v-cmd` is called as `CMD --image IN.png --prompt "..." --out OUT.mp4`. Wrap your own video model in
`generate()` of `scripts/i2v_template.py`.

### Python

```python
from PIL import Image
from usvg_studio import make_backend, vectorize, GenConfig
from usvg_studio.animate import animate, AnimateOptions
from usvg_studio.animate.flow import load_video

be = make_backend("vllm", base_url="http://GPU_HOST:10000/v1")
r = vectorize(Image.open("logo.png"), be, GenConfig(temperature=0.0))
frames, fps = load_video("drive.mp4")
anim = animate(r.svg, frames, fps, AnimateOptions(loop="pingpong"))
open("logo_animated.svg", "w").write(anim.svg)
```

### Gradio demo

```bash
USVG_BACKEND=vllm USVG_VLLM_URL=http://GPU_HOST:10000/v1 python app/app.py
# optional: USVG_I2V_CMD="python scripts/i2v_template.py" lets the demo generate the driving video
```

## How the animation works

```
image ──Unlimited-SVG──► SVG ─────────────────────────────┐
image ──any I2V model──► video ──► element-ID map ─► optical-flow tracking ─► motion groups ─► per-group similarity transform ─► SMIL SVG
```

1. **Element-ID map**: every drawable element gets a unique colour and is rendered without anti-aliasing, giving
   "which element is on top at each pixel" (`usvg_studio/labelmap.py`).
2. **Tracking**: the video's first frame is aligned to the SVG render with ECC, then DIS dense optical flow with a
   forward-backward consistency check tracks sample points inside each element.
3. **Motion groups**: adjacent elements that move consistently (deviation < `merge_px`) are merged; tiny elements
   join the neighbour they share the longest border with; groups that barely move stay static.
4. **Per-group transform**: each frame, flow on the whole group → RANSAC similarity transform, refined with masked
   ECC against the first-frame appearance (kept only when it lowers the error) to stop drift. Flat vector art has
   no interior texture, so the ECC mask includes the group's outline.
5. **Output**: transforms are converted to SVG user space (respecting parent `transform`s), decomposed into
   translate·rotate·scale, thinned with RDP and written as `animateTransform additive="sum"`. Consecutive siblings
   of a group are wrapped in one `<g>`; paint order never changes, so the result stays editable in Figma,
   Illustrator or Inkscape (Lottie Creator can import SMIL too).

## Tests

```bash
pytest -q                                   # 21 tests, CPU only, no model needed
python scripts/demo_synthetic.py examples/  # rebuild the synthetic demo in examples/
```

On a synthetic scene (a gradient ball on a parabola + a gradient triangle rotating 35° about its centroid) the
motion groups match ground truth exactly; ball rotation/scale error 0.04° / 0.1%, triangle 35.07° (truth 35°) and
scale 1.002; mean PSNR of reconstructed frames against the driving video ≈ 37 dB.

Calibration helpers for real model output: `scripts/make_calib.py`, `scripts/check_alignment.py`,
`scripts/batch_vectorize.py`, `scripts/probe_animatability.py`.

## Status and known limitations

- v0.1. Vectorization is calibrated on real model output (aspect ratios from 5:1 to 9:16, transparent PNGs).
  **The animation pipeline has not yet been validated on real I2V videos.**
- One similarity transform per motion group (rigid + uniform scale). Non-rigid motion (bending arms, facial
  expressions) is only approximated by finer groups; per-control-point deformation is planned.
- Elements fully hidden in the first frame stay static.
- The I2V video should keep the first frame identical to the image (no cropping, no large zoom).
- The `DiffusersI2V` driver is untested on GPU.

## Credits and license

Model and official inference code: Baidu ERNIE Multimodal Team, [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG)
([Hugging Face](https://huggingface.co/baidu/Unlimited-SVG)), MIT. Code in this repository: [MIT](LICENSE).
Demo inputs: public-domain icons by the Tango Desktop Project ([sources](examples/real/SOURCES.md)).
