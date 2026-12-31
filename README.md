# Interactive Multimodal Image Search

[![Live Demo on HF Spaces](https://img.shields.io/badge/Hugging%20Face-Live%20Space-blue)](https://huggingface.co/spaces/namkiett/ir-image-search)
[![HF Dataset Index](https://img.shields.io/badge/HF%20Dataset-Full%20COCO%202017%20(123k)-yellow)](https://huggingface.co/datasets/namkiett/ir-coco-2017-full-clip)

- **Video Demo**: **https://drive.google.com/file/d/1Hh5utQCxwhagoCK5gcdufOOsLcdz2vY7/view?usp=sharing**
- **Live Public Demo**: **https://huggingface.co/spaces/namkiett/ir-image-search** (direct app: `https://namkiett-ir-image-search.hf.space`)
- **Offline Index Dataset**: [`namkiett/ir-coco-2017-full-clip`](https://huggingface.co/datasets/namkiett/ir-coco-2017-full-clip) (**123,287 full COCO 2017 images**: `embeddings.npy` 126.25 MB + `metadata.json` 37.18 MB)
- **Student**: Trinh Vo Nam Kiet (`24125013`) — Information Retrieval, APCS Term 7

Search **123,287 full COCO 2017 (`train+val`) images** using **text**, a **reference image upload**, a **freehand sketch**, or any **weighted combination** (collapsed under *Multimodal Weights & Filters* by default) in a single unified **`openai/clip-vit-base-patch32`** embedding space (`22–27 ms` warm CPU query latency).

## Quick Setup (Local)

Requires [`uv`](https://docs.astral.sh/uv/) (Python 3.12 is installed automatically if missing):

```bash
git clone https://github.com/namkiet/ir-image-search.git
cd ir-image-search
uv sync
uv run python -m ir_search.app
```

Open **`http://127.0.0.1:7860`** in your browser.

- If you unzipped `24125013.zip` instead of cloning, run `uv sync` and `uv run python -m ir_search.app` inside the extracted folder.
- On first startup, `embeddings.npy` (126.25 MB) and `metadata.json` (37.18 MB) download automatically once from [`namkiett/ir-coco-2017-full-clip`](https://huggingface.co/datasets/namkiett/ir-coco-2017-full-clip) into the Hugging Face cache (keeping the repo and ZIP tiny).
- Locally, thumbnails stream progressively over HTTP so Gradio's loading spinner stops immediately after search; on HTTPS Hugging Face Spaces, thumbnails are fetched and cached server-side to avoid mixed-content errors.

> **No install option:** Try it in your browser at **https://huggingface.co/spaces/namkiett/ir-image-search** (runs on Hugging Face ZeroGPU; local runs 100% CPU with no quota).

## Rebuild Full COCO 2017 Index on Kaggle 2× T4 (Optional)

Built with the resumable, HF-synced notebook at [`notebooks/kaggle_build_full_coco_index.ipynb`](notebooks/kaggle_build_full_coco_index.ipynb).

## Run Tests

```bash
uv run python tests/test_retrieval.py
```

## AI Tools Disclosure

Antigravity (Google DeepMind coding assistant) was used in an **assistive role only** to draft Python code, indexing notebooks, formatting, and initial documentation. All architecture decisions, model/trade-off selections, verification, and final review were made by the author (Trinh Vo Nam Kiet).
