"""Gradio demo: image -> SVG -> animated SVG.

    USVG_BACKEND=vllm USVG_VLLM_URL=http://127.0.0.1:10000/v1 python app/app.py
    USVG_BACKEND=hf python app/app.py            # in-process (CUDA, transformers 4.46.3)
    USVG_I2V_CMD="python my_i2v.py" python app/app.py   # optional: generate the driving video
"""
from __future__ import annotations

import html
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402

from usvg_studio.animate import AnimateOptions, animate, render_frames, save_gif  # noqa: E402
from usvg_studio.animate.i2v import CommandDriver, VideoFileDriver  # noqa: E402
from usvg_studio.backends import GenConfig, make_backend  # noqa: E402
from usvg_studio.vectorize import VectorizeOptions, vectorize  # noqa: E402

_backend = None


def backend():
    global _backend
    if _backend is None:
        kind = os.environ.get("USVG_BACKEND", "vllm")
        if kind == "vllm":
            _backend = make_backend("vllm", base_url=os.environ.get("USVG_VLLM_URL", "http://127.0.0.1:10000/v1"))
        else:
            _backend = make_backend("hf", model_name=os.environ.get("USVG_HF_MODEL", "baidu/Unlimited-SVG"))
    return _backend


def _svg_html(svg: str, height: int = 480) -> str:
    # iframe keeps the SVG's SMIL clock and CSS isolated from the Gradio page
    return (f'<iframe style="width:100%;height:{height}px;border:0;background:#fff" '
            f'srcdoc="{html.escape(svg, quote=True)}"></iframe>')


def _save(text: str, suffix: str) -> str:
    f = tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False, encoding="utf-8")
    f.write(text)
    f.close()
    return f.name


def run_vectorize(image, temperature, max_tokens, keep_alpha, remove_bg):
    if image is None:
        raise gr.Error("upload an image")
    r = vectorize(image, backend(), GenConfig(temperature=temperature, max_new_tokens=int(max_tokens)),
                  VectorizeOptions(keep_transparency=keep_alpha, remove_background=remove_bg))
    st = r.stats()
    info = (f"{r.seconds:.1f}s · tokens {r.n_tokens} · elements {st.n_drawables} "
            f"(paths {st.n_paths}, text {st.n_text}) · {st.bytes / 1024:.0f} KB"
            + (" · TRUNCATED" if r.truncated else "") + ("\n" + "\n".join(r.notes) if r.notes else ""))
    return _svg_html(r.svg), _save(r.svg, ".svg"), info, r.svg


def run_animate(svg, image, video, prompt, fps, loop, merge_px):
    if not svg:
        raise gr.Error("vectorize an image first")
    if video:
        frames, vfps = VideoFileDriver(video)(None)
    elif os.environ.get("USVG_I2V_CMD"):
        if image is None:
            raise gr.Error("the I2V model needs the source image")
        frames, vfps = CommandDriver(os.environ["USVG_I2V_CMD"])(image, prompt)
    else:
        raise gr.Error("upload a driving video (or start the app with USVG_I2V_CMD set)")
    res = animate(svg, frames, fps or vfps, AnimateOptions(loop=loop, merge_px=merge_px))
    gif = tempfile.NamedTemporaryFile(suffix=".gif", delete=False).name
    save_gif(render_frames(svg, res), gif, res.fps)
    return _svg_html(res.svg), _save(res.svg, ".svg"), gif, "\n".join(res.notes)


with gr.Blocks(title="Unlimited-SVG Studio") as demo:
    gr.Markdown("# Unlimited-SVG Studio\nImage → editable SVG → animated SVG (driven by any image-to-video model)")
    svg_state = gr.State("")
    with gr.Tab("1 · Image → SVG"):
        with gr.Row():
            with gr.Column():
                img = gr.Image(type="pil", image_mode="RGBA", label="Image")
                temp = gr.Slider(0, 1.0, value=0.0, step=0.05, label="Temperature (0 = diagrams/CAD, 0.5–0.8 = photos)")
                mtok = gr.Slider(1024, 32000, value=30000, step=512, label="Max new tokens")
                keep_alpha = gr.Checkbox(True, label="Keep transparency (PNG alpha)")
                remove_bg = gr.Checkbox(False, label="Remove full-canvas background")
                go = gr.Button("Vectorize", variant="primary")
            with gr.Column():
                view = gr.HTML()
                dl = gr.File(label="SVG")
                info = gr.Textbox(label="Info", lines=3)
        go.click(run_vectorize, [img, temp, mtok, keep_alpha, remove_bg], [view, dl, info, svg_state])
    with gr.Tab("2 · Animate"):
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Driving video (first frame ≈ the image)")
                prompt = gr.Textbox(label="Motion prompt (only with USVG_I2V_CMD)")
                fps = gr.Number(0, label="FPS override (0 = from video)")
                loop = gr.Radio(["pingpong", "loop"], value="pingpong", label="Loop")
                merge = gr.Slider(0.5, 6, value=1.5, step=0.1, label="Grouping tolerance (px)")
                go2 = gr.Button("Animate", variant="primary")
            with gr.Column():
                view2 = gr.HTML()
                dl2 = gr.File(label="Animated SVG")
                gif = gr.Image(label="GIF preview")
                info2 = gr.Textbox(label="Info", lines=3)
        go2.click(run_animate, [svg_state, img, video, prompt, fps, loop, merge], [view2, dl2, gif, info2])

if __name__ == "__main__":
    demo.queue().launch(server_name=os.environ.get("HOST", "0.0.0.0"), server_port=int(os.environ.get("PORT", 7860)))
