"""Gradio pure-Python multimodal image search interface."""

from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import gradio as gr
import numpy as np
import requests
from PIL import Image

from ir_search.clip_encoder import (
    ClipEncoder,
    DINO_MODEL_REPO,
    DinoEdgeEncoder,
    HF_INDEX_REPO,
    ImageIndex,
    MODEL_REPO,
    combine_embeddings,
)

# Use ZeroGPU automatically when deployed on Hugging Face Spaces; no-op locally
try:
    import spaces

    _gpu = spaces.GPU(duration=30)
except ImportError:
    def _gpu(fn):
        return fn

def _extract_sketch_image(sketch: Any) -> Image.Image | None:
    """Extract a non-blank RGB PIL image from Gradio Sketchpad output."""
    if sketch is None:
        return None
    img = sketch.get("composite") if isinstance(sketch, dict) else sketch
    if img is None:
        return None
    if not isinstance(img, Image.Image):
        img = Image.fromarray(np.asarray(img))
    # Composite transparency onto white so black strokes stay visible to CLIP
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(bg, rgba).convert("RGB")
    else:
        rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    # Treat nearly uniform canvases (e.g. untouched white pad) as empty
    if float(arr.std()) < 2.0:
        return None
    return rgb


def _fetch_thumbnail(item: dict) -> Image.Image | str:
    """Fetch a thumbnail server-side so HTTPS pages avoid mixed-content blocks on COCO HTTP."""
    for candidate in (item["url"], (item.get("page_url") or "").replace("http://", "https://")):
        if not candidate:
            continue
        try:
            resp = requests.get(candidate, timeout=6)
            if resp.status_code == 200 and len(resp.content) > 512:
                return Image.open(io.BytesIO(resp.content)).convert("RGB")
        except Exception:
            continue
    return item["url"]


def _load_gallery_items(pairs: list[tuple[dict, str]]) -> list[tuple[Image.Image | str, str]]:
    if not pairs:
        return []
    with ThreadPoolExecutor(max_workers=min(12, len(pairs))) as pool:
        images = list(pool.map(lambda p: _fetch_thumbnail(p[0]), pairs))
    return [(img, caption) for img, (_, caption) in zip(images, pairs)]


def build_app() -> gr.Blocks:
    encoder = ClipEncoder()
    dino_encoder = DinoEdgeEncoder()
    index = ImageIndex.load()
    categories = ["All", *index.categories]

    @_gpu
    def run_search(
        text_query: str,
        ref_image: Image.Image | None,
        sketch_input: Any,
        text_weight: float,
        image_weight: float,
        sketch_weight: float,
        category: str,
        top_k: int,
    ) -> tuple[list[tuple[str, str]], str, list[dict], str]:
        t0 = time.perf_counter()
        clip_pairs: list[tuple[np.ndarray | None, float]] = []
        used: list[str] = []

        cleaned_text = (text_query or "").strip()
        if cleaned_text and text_weight > 0:
            clip_pairs.append((encoder.encode_text(cleaned_text), text_weight))
            used.append(f"text ({text_weight:.1f})")

        if ref_image is not None and image_weight > 0:
            clip_pairs.append((encoder.encode_image(ref_image), image_weight))
            used.append(f"image ({image_weight:.1f})")

        clip_weight_total = sum(w for emb, w in clip_pairs if emb is not None and w > 0)
        clip_vec = combine_embeddings(clip_pairs)

        sketch_vec: np.ndarray | None = None
        sketch_img = _extract_sketch_image(sketch_input)
        if sketch_img is not None and sketch_weight > 0:
            if index.edge_embeddings is not None:
                sketch_vec = dino_encoder.encode_sketch(sketch_img)
                used.append(f"sketch-DINOv2 ({sketch_weight:.1f})")
            else:
                clip_pairs.append((encoder.encode_image(sketch_img), sketch_weight))
                clip_weight_total += sketch_weight
                clip_vec = combine_embeddings(clip_pairs)
                used.append(f"sketch-CLIP ({sketch_weight:.1f})")

        results, score_mode = index.search_multimodal(
            clip_query=clip_vec,
            sketch_query=sketch_vec,
            clip_weight=clip_weight_total,
            sketch_weight=sketch_weight,
            top_k=int(top_k),
            category=category,
        )
        if score_mode == "none":
            return (
                [],
                "Enter a text query, upload a reference image, or draw a sketch (with weight > 0).",
                [],
                "",
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        gallery_items = _load_gallery_items(
            [(item, f"{score:.3f} · {item['title']}") for item, score in results]
        )
        result_meta = [
            {**item, "score": round(score, 4), "score_mode": score_mode}
            for item, score in results
        ]
        status = (
            f"**{len(results)} results** in **{elapsed_ms:.0f} ms** · "
            f"Modalities: {', '.join(used)} · Score: `{score_mode}`"
        )
        return (
            gallery_items,
            status,
            result_meta,
            "Click any result thumbnail above to inspect its metadata and source link.",
        )

    def on_select_result(results_state: list[dict], evt: gr.SelectData) -> str:
        if not results_state or evt.index >= len(results_state):
            return ""
        item = results_state[evt.index]
        page_url = item.get("page_url") or item["url"]
        mode_label = item.get("score_mode", "Cosine Similarity")
        return (
            f"### Selected Result\n"
            f"- **Title**: {item['title']}\n"
            f"- **Category**: `{item.get('category', 'uncategorized')}`\n"
            f"- **Score ({mode_label})**: `{item.get('score', 0.0):.4f}`\n"
            f"- **Resolution**: `{item.get('width', '?')} × {item.get('height', '?')}`\n"
            f"- **Source**: [{item.get('source', 'Web')}]({page_url}) · "
            f"[Direct Image]({item['url']})"
        )

    def browse_catalog(category: str, top_k: int) -> tuple[list[tuple[str, str]], str, list[dict]]:
        items = [
            item
            for item in index.metadata
            if category == "All" or item.get("category") == category
        ][: int(top_k)]
        gallery = _load_gallery_items(
            [(item, f"{item['category']} · {item['title']}") for item in items]
        )
        status = (
            f"Showing **{len(items)}** indexed images (Category: `{category}`) · "
            f"Total catalog: **{len(index.metadata)}** URLs (embeddings-only index)"
        )
        return gallery, status, [{**item, "score": 0.0} for item in items]

    with gr.Blocks(title="Interactive Multimodal Image Search") as demo:
        results_state = gr.State([])

        gr.Markdown(
            f"# Interactive Multimodal Image Search\n"
            f"Search **{len(index.metadata)}** images from **COCO `val2017`** using **text**, "
            f"**reference image upload**, **freehand sketch**, or any **weighted combination**. "
            f"Text/image: **`{MODEL_REPO}`** · Sketch shape matching: **`{DINO_MODEL_REPO}`** on Canny edge maps "
            f"([HF Dataset](https://huggingface.co/datasets/{HF_INDEX_REPO}))."
        )

        with gr.Row():
            with gr.Column(scale=5):
                text_input = gr.Textbox(
                    label="Text Query",
                    placeholder="e.g., sunset over mountain lake, red sports car, cute cat...",
                    lines=2,
                )

                with gr.Tabs():
                    with gr.Tab("Reference Image"):
                        image_input = gr.Image(
                            label="Upload Reference Image",
                            type="pil",
                            sources=["upload", "clipboard"],
                            height=240,
                        )
                    with gr.Tab("Sketch Canvas"):
                        sketch_input = gr.Sketchpad(
                            label="Draw a Sketch (auto-cropped & matched via DINOv2 edge maps)",
                            type="pil",
                            canvas_size=(320, 240),
                            brush=gr.Brush(
                                colors=["#000000", "#1d3557", "#e63946", "#2a9d8f", "#f4a261"],
                                default_size=6,
                            ),
                        )

                with gr.Accordion("Multimodal Weights & Filters", open=False):
                    with gr.Row():
                        text_w = gr.Slider(0.0, 2.0, value=1.0, step=0.1, label="Text Weight")
                        image_w = gr.Slider(0.0, 2.0, value=1.0, step=0.1, label="Image Weight")
                        sketch_w = gr.Slider(0.0, 2.0, value=0.8, step=0.1, label="Sketch Weight")
                    with gr.Row():
                        category_dd = gr.Dropdown(
                            choices=categories, value="All", label="Category Filter"
                        )
                        top_k_slider = gr.Slider(4, 24, value=12, step=1, label="Top-K Results")

                with gr.Row():
                    search_btn = gr.Button("Search", variant="primary", scale=2)
                    browse_btn = gr.Button("Browse Catalog", scale=1)
                    clear_btn = gr.Button("Clear", scale=1)

            with gr.Column(scale=7):
                status_md = gr.Markdown(
                    f"Ready — **{len(index.metadata)}** images indexed across "
                    f"**{len(index.categories)}** categories. Click **Search** or choose an example."
                )
                gallery = gr.Gallery(
                    label="Search Results",
                    columns=4,
                    rows=3,
                    height=520,
                    object_fit="cover",
                    show_label=True,
                )
                details_md = gr.Markdown(
                    "Click any result thumbnail above to inspect its metadata and source link."
                )

        search_inputs = [
            text_input,
            image_input,
            sketch_input,
            text_w,
            image_w,
            sketch_w,
            category_dd,
            top_k_slider,
        ]
        search_btn.click(
            fn=run_search,
            inputs=search_inputs,
            outputs=[gallery, status_md, results_state, details_md],
        )
        text_input.submit(
            fn=run_search,
            inputs=search_inputs,
            outputs=[gallery, status_md, results_state, details_md],
        )
        browse_btn.click(
            fn=browse_catalog,
            inputs=[category_dd, top_k_slider],
            outputs=[gallery, status_md, results_state],
        )
        gallery.select(
            fn=on_select_result,
            inputs=[results_state],
            outputs=[details_md],
        )
        clear_btn.click(
            fn=lambda: ("", None, None, 1.0, 1.0, 0.8, "All", 12, [], "Cleared.", "", []),
            outputs=[
                text_input,
                image_input,
                sketch_input,
                text_w,
                image_w,
                sketch_w,
                category_dd,
                top_k_slider,
                gallery,
                status_md,
                details_md,
                results_state,
            ],
        )

        # Populate initial gallery preview on page load
        demo.load(
            fn=browse_catalog,
            inputs=[category_dd, top_k_slider],
            outputs=[gallery, status_md, results_state],
        )

    return demo


def main() -> None:
    app = build_app()
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)


if __name__ == "__main__":
    main()
