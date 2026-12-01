<h1 align="center">Unlimited-SVG for ComfyUI</h1>

<p align="center">
  <a href="README.md"><img alt="English" src="https://img.shields.io/badge/lang-English-lightgrey"></a>
  <a href="README_zh.md"><img alt="简体中文" src="https://img.shields.io/badge/lang-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-blue"></a>
  &nbsp;
  <a href="https://huggingface.co/baidu/Unlimited-SVG"><img alt="Hugging Face 模型" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-baidu%2FUnlimited--SVG-yellow"></a>
  <a href="https://github.com/baidu/Unlimited-SVG"><img alt="上游模型仓库" src="https://img.shields.io/badge/GitHub-baidu%2FUnlimited--SVG-181717?logo=github"></a>
  <a href="LICENSE"><img alt="许可证：MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

<p align="center"><b>把图标、logo 和扁平插画转成体积小、可编辑的 SVG——在 ComfyUI 里，用你自己的 GPU。</b><br>
围绕百度开源的 <a href="https://huggingface.co/baidu/Unlimited-SVG">Unlimited-SVG</a> 模型（图像 → SVG，MIT）做的节点和工具。</p>

<p align="center"><img src="examples/real/hero_row.png" width="720" alt="输入 PNG，输出可编辑 SVG"></p>

<p align="center"><sub>每组左边是输入 PNG，右边是 Unlimited-SVG 原样输出再渲染回来的结果，底下的棋盘格用来显示透明区域。
输入是公共领域的 Tango 图标（<a href="examples/real/SOURCES.md">来源</a>），大图对比见 <a href="examples/real/">examples/real/</a>。</sub></p>

## 相比官方推理脚本多了什么

- **ComfyUI 节点**：`Backend`（vLLM 服务或进程内加载）→ `Image → SVG` → `Save SVG` / `SVG → Image`，另有 `Animate SVG from Video`。
- **输出回到原图坐标**：模型画在加了灰边的 2048² 正方形上，我们把它映射回原图的尺寸和宽高比。
- **透明 PNG 保持透明**：把 `LoadImage` 的 `MASK` 接上，模型在透明区域背后画的底板会被去掉（放到深色背景上没有白框）。
- **修复**：截断的输出会被干净地闭合，退化的重复元素会被删掉，导致不同渲染器结果不一致的重复 id 会被改名，坐标会被压缩精度。
- **SVG → 动画 SVG**（实验性）：用任意图生视频模型生成一段视频来驱动 SVG，得到浏览器可直接播放、仍然可编辑的 SMIL 动画。

## 快速开始（ComfyUI）

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/gulucaptain/ComfyUI-Unlimited-SVG.git
pip install -r ComfyUI-Unlimited-SVG/requirements.txt
```

重启 ComfyUI，把 [comfyui/workflows/unlimited_svg_vectorize.json](comfyui/workflows/unlimited_svg_vectorize.json) 拖进界面，
然后在 `Unlimited-SVG Backend` 节点里选后端：

| 后端 | 准备 | 速度（H200，一个图标） | 显存 |
|---|---|---|---|
| `vllm`（推荐） | 启动一次官方 vLLM 服务（[见下文](#启动模型服务)） | 约 1–4 秒 | H200 上 `--gpu-memory-utilization 0.12` 约 17 GB |
| `hf` | `pip install -r requirements-hf.txt`（**会把 transformers 固定到 4.46.3**，可能弄坏其他节点包） | 约 10 秒 | 约 13 GB |

### 节点（分类 `Unlimited-SVG`）

| 节点 | 作用 |
|---|---|
| Unlimited-SVG Backend | vLLM 地址，或在进程内加载 HF 模型 |
| Unlimited-SVG Image → SVG | `IMAGE`（可选接 `LoadImage` 的 `MASK` 保留透明）→ SVG 字符串、预览图、信息 |
| SVG → Image | 渲染 SVG |
| Save SVG | 写入 ComfyUI 的 output 目录 |
| Animate SVG from Video | SVG + 帧序列（例如来自 I2V 节点或 `LoadVideo`）→ 动画 SVG + 预览帧 |

## 擅长什么、不擅长什么

最适合**图标、logo、UI 和扁平插画**。扫描的海报、照片和纹理很重的作品经常失败：模型可能陷入重复循环直到 token 上限、认错风格化的文字，或者漏掉大块图形。节点的 `info` 输出会报告是否截断。照片类建议把温度设到 0.5–0.8，比贪心解码效果好。

## 启动模型服务

模型需要 x86-64 Linux 和支持 BF16 的 NVIDIA GPU（官方要求）。把模型跑成 **vLLM 服务**，ComfyUI 环境就不用装官方钉死的 `transformers==4.46.3`。命令照搬官方 README：

```bash
uv venv .venv-svg-vllm --python 3.12
uv pip install --python .venv-svg-vllm/bin/python vllm==0.33.0 torch==2.14.0 nvidia-cudnn-cu13==9.24.0.43 openai==3.60.0 pillow==13.0.0
# 官方要求：先把 vLLM 的 DeepSeek-OCR 处理器改成 2048×2048、不切块
# （见官方 README 的 "Set the server image processor"）
.venv-svg-vllm/bin/vllm serve baidu/Unlimited-SVG --served-model-name Unlimited-SVG --trust-remote-code \
  --no-enable-prefix-caching --mm-processor-cache-gb 0 --limit-mm-per-prompt '{"image":1}' \
  --max-model-len 32768 --max-num-seqs 4 --gpu-memory-utilization 0.12 --host 127.0.0.1 --port 10000
```

- `--gpu-memory-utilization` 是占**整张卡**显存的比例，启动时一次性占下。权重约 6.3 GB（总参数 3B；“0.5B”是这个 MoE 模型每个 token 实际激活的参数量，不是模型大小），其余全部用作 KV 缓存。4 路 × 32k token 只需约 7.5 GB KV，所以 141 GB 的 H200 上 0.12 就够；24 GB 的卡大约设 0.7。
- 官方钉死的 vLLM/torch 是 CUDA 13 构建。驱动只支持到 CUDA 12.x 的数据中心 GPU，可以用 NVIDIA 的用户态前向兼容库 [cuda_compat](https://developer.download.nvidia.com/compute/cuda/redist/cuda_compat/)：解压后加到 vLLM 进程的 `LD_LIBRARY_PATH`。同时设 `VLLM_USE_FLASHINFER_SAMPLER=0`，避免 vLLM 在运行时编译 FlashInfer 采样算子。

## 其他用法

### 作为 Python 包安装

```bash
git clone https://github.com/gulucaptain/ComfyUI-Unlimited-SVG.git && cd ComfyUI-Unlimited-SVG
pip install -e ".[vllm-client,app,eval,dev]"     # 需要进程内后端时再加上 ",hf"
```

### CLI

```bash
# 图像 → SVG（默认贪心解码；照片可以试试 --temperature 0.6）
usvg vectorize logo.png -o logo.svg --url http://GPU_HOST:10000/v1 --stream

# SVG + 驱动视频 → 动画 SVG（视频首帧应与原图一致，小的平移/缩放会自动对齐）
usvg animate logo.svg --video drive.mp4 -o logo_animated.svg --gif preview.gif

# 一步到位：图像 → SVG → 调用你自己的 I2V 脚本生成视频 → 动画
usvg pipeline logo.png -o logo_animated.svg --svg-out logo.svg \
     --i2v-cmd "python scripts/i2v_template.py" --prompt "the character waves"
```

`--i2v-cmd` 的调用方式是 `CMD --image IN.png --prompt "..." --out OUT.mp4`。把你自己的视频模型包进 `scripts/i2v_template.py` 的 `generate()` 即可。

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

### Gradio Demo

```bash
USVG_BACKEND=vllm USVG_VLLM_URL=http://GPU_HOST:10000/v1 python app/app.py
# 可选：设置 USVG_I2V_CMD="python scripts/i2v_template.py"，让 Demo 直接生成驱动视频
```

## 动画是怎么做的

```
image ──Unlimited-SVG──► SVG ─────────────────────────────┐
image ──任意 I2V 模型───► 视频 ──► 元素 ID 图 ─► 光流跟踪 ─► 运动分组 ─► 每组相似变换 ─► SMIL 动画 SVG
```

1. **元素 ID 图**：每个可绘制元素换成唯一的颜色，关闭抗锯齿渲染，得到“每个像素最上层是哪个元素”（`usvg_studio/labelmap.py`）。
2. **跟踪**：先用 ECC 把视频首帧对齐到 SVG 渲染图，再用 DIS 稠密光流加前后向一致性检查，跟踪每个元素内的采样点。
3. **运动分组**：相邻且运动一致（偏差 < `merge_px`）的元素合成一组；很小的元素并入共享边界最长的邻居；几乎不动的组保持静止。
4. **每组变换**：逐帧对整组做光流 → RANSAC 相似变换，再用带掩码的 ECC 对照首帧外观做校正（只在误差下降时采用），防止漂移累积。扁平矢量图内部没有纹理，所以 ECC 掩码包含组的轮廓。
5. **写出**：变换换算到 SVG 用户坐标（考虑父节点的 `transform`），分解成 translate·rotate·scale，用 RDP 精简关键帧后写成 `animateTransform additive="sum"`。同组连续的兄弟元素包进一个 `<g>`；绘制顺序不变，所以结果仍可在 Figma、Illustrator、Inkscape 里编辑（Lottie Creator 也能导入 SMIL）。

## 测试

```bash
pytest -q                                   # 21 项测试，只需 CPU，不需要模型
python scripts/demo_synthetic.py examples/  # 重新生成 examples/ 下的合成演示
```

在合成场景上（渐变球做抛物线运动 + 渐变三角形绕质心旋转 35°），运动分组与真值完全一致；球的旋转/缩放误差为 0.04° / 0.1%，三角形为 35.07°（真值 35°）、缩放 1.002；重建帧相对驱动视频的平均 PSNR ≈ 37 dB。

针对真实模型输出的校准工具：`scripts/make_calib.py`、`scripts/check_alignment.py`、`scripts/batch_vectorize.py`、`scripts/probe_animatability.py`。

## 状态与已知限制

- v0.1。矢量化已在真实模型输出上校准（宽高比 5:1 到 9:16、透明 PNG）。**动画管线还没有在真实 I2V 视频上验证。**
- 每个运动组只用一个相似变换（刚体 + 等比缩放）。手臂弯曲、表情等非刚性运动只能靠分得更细的组来近似；逐控制点形变在计划中。
- 首帧中被完全遮挡的元素保持静止。
- I2V 视频的首帧要尽量与原图一致（不裁切、不大幅缩放）。
- `DiffusersI2V` 驱动器还没有在 GPU 上测试过。

## 致谢与许可

模型与官方推理代码：Baidu ERNIE Multimodal Team，[baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG)（[Hugging Face](https://huggingface.co/baidu/Unlimited-SVG)），MIT。本仓库代码：[MIT](LICENSE)。
演示输入：Tango Desktop Project 的公共领域图标（[来源](examples/real/SOURCES.md)）。
