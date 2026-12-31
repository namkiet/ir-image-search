# Design Specification — Interactive Image Search System

- **Course**: Information Retrieval (APCS, Term 7)
- **Assignment**: Develop Interactive Interface for Image/Video Search
- **Opened**: Wednesday, 2 December 2026, 12:00 AM
- **Due**: Thursday, 31 December 2026, 11:59 PM
- **Student**: Trinh Vo Nam Kiet (`24125013`)
- **GitHub Repository**: `https://github.com/namkiet/ir-image-search` (public)
- **Live HF Space Demo**: `https://huggingface.co/spaces/namkiett/ir-image-search` (`https://namkiett-ir-image-search.hf.space`)
- **HF Index Repository**: `https://huggingface.co/datasets/namkiett/ir-coco-2017-full-clip` (public, 123,287 full COCO 2017 images)

## 1. Final Architecture Decisions

| Decision | Choice | Why |
| :--- | :--- | :--- |
| Unified Backbone | **PyTorch `openai/clip-vit-base-patch32`** (`transformers` `CLIPModel` + `CLIPProcessor`) | Single shared 512-d vector space for text, reference photos, AND sketches; exact 4-decimal match between Colab T4 and local CPU. |
| Sketch Retrieval | **Zero-shot CLIP on tightly cropped, color-preserving square sketch** (no `MinFilter(3)`) | Benchmarked 4 zero-training SBIR methods (200 *Quick, Draw!* × 5,000 COCO `val2017`): CLIP beat DINOv2-small + Canny by **5.2× mAP@100 (`3.73%` vs `0.72%`)** and **2.2× P@10 (`12.0%` vs `5.4%`)** with **0 MB extra model/index**; removing `MinFilter(3)` improved CLIP sketch classification from `68.0%` → `74.0%`. DINOv2 was removed completely. |
| Multimodal Fusion | **L2-normalized weighted sum** in CLIP space | Direct cosine similarity across text, image, and sketch — no scale mismatch. |
| Dataset & Index | **Full COCO 2017 (`train+val`, 123,287 images)**, **embeddings-only** (`embeddings.npy`: 126.25 MB `fp16` + `metadata.json`: 37.18 MB = **163.43 MB total**) | Hosted publicly on HF Hub (`namkiett/ir-coco-2017-full-clip`) and auto-downloaded once so repo & ZIP stay tiny (~1 MB). |
| Offline Indexing | **Kaggle 2× T4 GPU** running resumable `notebooks/kaggle_build_full_coco_index.ipynb` | Frequent ETA logging + HF checkpoint sync/resume every 20 batches. |
| App Stack | **Gradio** pure-Python UI managed with **`uv`** (Python 3.12) | Single command to run, built-in `Sketchpad`, `Gallery`, collapsed weights accordion, server-side HTTPS thumbnail fetching. |
| Report | **LaTeX** (`report/main.tex` importing `report/content/*.tex`), compiled to `report/main.pdf` | Modular academic report format. |

## 2. Verification Summary

- **Colab vs. Local Alignment**: `"red sports car on road"` matched to 4 decimals (`0.2806`, `0.2680`, `0.2593`).
- **4-Method SBIR Audit** (200 *Quick, Draw!* × 5,000 COCO `val2017`, random `P@10 = 4.49%`, text ceiling `P@10 = 76.0%`): Zero-shot CLIP (`mAP@100 = 3.73%`, `P@10 = 12.0%`), Edge-Map CLIP (`1.85%`, `9.8%`), Edge+HOG (`0.83%`, `5.5%`), DINOv2-small+Canny (`0.72%`, `5.4%`).
- **Unified CLIP Clock Sketch Test (local CPU, 5,000 images)**: pure sketch (no text) → **3/3 clocks at top** (`0.7771`, `0.7678`, `0.7659`, warm `289 ms`); fused with `"wall clock"` → **5/5 clocks** (`0.6264`, `0.6214`, `0.6159`, `0.6123`, `0.6099`, warm `201 ms`).
- **AI Tools Disclosure**: Antigravity (Google DeepMind coding assistant) was used in an **assistive role only**; all decisions, trade-off selections, verification, and final review were performed by Trinh Vo Nam Kiet.
