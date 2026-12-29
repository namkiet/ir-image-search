# Interactive Multimodal Image Search

[![Live Demo on HF Spaces](https://img.shields.io/badge/Hugging%20Face-Live%20Space-blue)](https://huggingface.co/spaces/namkiett/ir-image-search)
[![HF Dataset Index](https://img.shields.io/badge/HF%20Dataset-COCO%20val2017%20Index-yellow)](https://huggingface.co/datasets/namkiett/ir-coco-val2017-clip)

- **Live Public Demo**: **https://huggingface.co/spaces/namkiett/ir-image-search** (direct app: `https://namkiett-ir-image-search.hf.space`)
- **Offline Index Dataset**: [`namkiett/ir-coco-val2017-clip`](https://huggingface.co/datasets/namkiett/ir-coco-val2017-clip) (5,000 COCO `val2017` images, `embeddings.npy` + `edge_embeddings.npy` + `metadata.json`)
- **Student**: Trinh Vo Nam Kiet (`24125013`) — Information Retrieval, APCS Term 7

Search **5,000 COCO `val2017` images** using **text**, a **reference image upload**, a **freehand sketch**, or any **weighted combination** (collapsed under *Multimodal Weights & Filters* by default):
- **Text & Image Backbone**: `openai/clip-vit-base-patch32` (PyTorch + `transformers`)
- **Sketch Shape Backbone**: `facebook/dinov2-small` on inverted Canny edge maps (with tight stroke auto-cropping)
- **Fusion**: Per-modality **z-score standardized late score fusion** (`w_clip * z_clip + w_sketch * z_dino`)

## Quick Setup (Local)

Requires [`uv`](https://docs.astral.sh/uv/) (Python 3.12 is installed automatically if missing):

```bash
git clone https://github.com/namkiet/ir-image-search.git
cd ir-image-search
uv sync
uv run python -m ir_search.app
```

Open **`http://127.0.0.1:7860`** in your browser.

- If you unzipped `24125013.zip` instead of cloning, just run `uv sync` and `uv run python -m ir_search.app` inside the extracted folder.
- If `data/*.npy` or `data/metadata.json` is missing locally, the app automatically downloads them from [`namkiett/ir-coco-val2017-clip`](https://huggingface.co/datasets/namkiett/ir-coco-val2017-clip).
- On the first text query, `openai/clip-vit-base-patch32` (~605 MB) is cached; on the first sketch query, `facebook/dinov2-small` (~88 MB) is cached.

> **No install option:** Try it immediately in your browser at **https://huggingface.co/spaces/namkiett/ir-image-search**.

## Rebuild Offline Indexes on Google Colab (Optional)

Both row-aligned 5,000-image indexes were built on a single Colab Tesla T4 GPU (**86 s** CLIP + **105 s** DINOv2 edge maps):

```bash
colab run --gpu T4 --keep --session coco-clip --timeout 300 scripts/colab_build_coco_index.py
colab download -s coco-clip /content/embeddings.npy data/embeddings.npy
colab download -s coco-clip /content/metadata.json data/metadata.json
colab stop -s coco-clip

colab run --gpu T4 --keep --session coco-dino --timeout 300 scripts/colab_build_dino_edge_index.py
colab download -s coco-dino /content/edge_embeddings.npy data/edge_embeddings.npy
colab stop -s coco-dino
```

## Run Tests

```bash
uv run python tests/test_retrieval.py
```

## AI Tools Disclosure

Antigravity (Google DeepMind coding assistant) was used for architecture planning, SBIR method comparison, Python implementation, Colab CLI indexing orchestration, integrated browser testing, Hugging Face Space deployment, documentation, and LaTeX report drafting. All retrieval uses open-source PyTorch weights.
