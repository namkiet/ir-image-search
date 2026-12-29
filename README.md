# Interactive Multimodal Image Search

[![Live Demo on HF Spaces](https://img.shields.io/badge/Hugging%20Face-Live%20Space-blue)](https://huggingface.co/spaces/namkiett/ir-image-search)
[![HF Dataset Index](https://img.shields.io/badge/HF%20Dataset-COCO%20val2017%20Index-yellow)](https://huggingface.co/datasets/namkiett/ir-coco-val2017-clip)

- **Live Public Demo**: **https://huggingface.co/spaces/namkiett/ir-image-search** (direct app: `https://namkiett-ir-image-search.hf.space`)
- **Offline Index Dataset**: [`namkiett/ir-coco-val2017-clip`](https://huggingface.co/datasets/namkiett/ir-coco-val2017-clip) (5,000 COCO `val2017` images, `embeddings.npy` 5.12 MB + `metadata.json` 1.48 MB)
- **Student**: Trinh Vo Nam Kiet (`24125013`) — Information Retrieval, APCS Term 7

Search **5,000 COCO `val2017` images** using **text**, a **reference image upload**, a **freehand sketch**, or any **weighted combination** (collapsed under *Multimodal Weights & Filters* by default) in a single unified **`openai/clip-vit-base-patch32`** embedding space (chosen after benchmarking 4 zero-training SBIR methods on Colab T4 — CLIP beat DINOv2-small + Canny by **5.2× mAP@100** with 0 MB extra storage).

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
- Missing files in `data/` download automatically from [`namkiett/ir-coco-val2017-clip`](https://huggingface.co/datasets/namkiett/ir-coco-val2017-clip).
- On first query, `openai/clip-vit-base-patch32` (~605 MB) is cached locally.

> **No install option:** Try it in your browser at **https://huggingface.co/spaces/namkiett/ir-image-search** (runs on Hugging Face ZeroGPU; local runs 100% CPU with no quota).

## Rebuild Offline Index & SBIR Benchmark on Colab (Optional)

```bash
colab run --gpu T4 --keep --session coco-clip --timeout 300 scripts/colab_build_coco_index.py
colab download -s coco-clip /content/embeddings.npy data/embeddings.npy
colab download -s coco-clip /content/metadata.json data/metadata.json
colab stop -s coco-clip

colab run --gpu T4 --keep --session sbir-bench --timeout 420 scripts/colab_benchmark_sbir.py
```

## Run Tests

```bash
uv run python tests/test_retrieval.py
```

## AI Tools Disclosure

Antigravity (Google DeepMind coding assistant) was used in an **assistive role only** to draft Python code, indexing scripts, formatting, and initial documentation. All architecture decisions, model/trade-off selections, verification, and final review were made by the author (Trinh Vo Nam Kiet).
