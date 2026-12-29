# Design Specification — Interactive Image Search System

- **Course**: Information Retrieval (APCS, Term 7)
- **Assignment**: Develop Interactive Interface for Image/Video Search
- **Opened**: Wednesday, 2 December 2026, 12:00 AM
- **Due**: Thursday, 31 December 2026, 11:59 PM
- **Student**: Trinh Vo Nam Kiet (`24125013`)
- **GitHub Repository**: `https://github.com/namkiet/ir-image-search` (public)
- **Live HF Space Demo**: `https://huggingface.co/spaces/namkiett/ir-image-search` (`https://namkiett-ir-image-search.hf.space`)
- **HF Index Repository**: `https://huggingface.co/datasets/namkiett/ir-coco-val2017-clip` (public)

## 1. Final Architecture Decisions

| Decision | Choice | Why |
| :--- | :--- | :--- |
| Text & Photo Backbone | **PyTorch `openai/clip-vit-base-patch32`** (`transformers` `CLIPModel` + `CLIPProcessor`) | Exact 100% alignment between Colab T4 offline index and local inference (4-decimal-place verified). |
| Sketch Shape Backbone | **`facebook/dinov2-small` on inverted Canny edge maps** + tight stroke auto-crop & `MinFilter(3)` thickening | Best zero-training SBIR shape/contour accuracy among ranked methods; avoids extra local deps (`cv2.Canny` runs only on Colab). |
| Multimodal Fusion | **Per-modality z-score standardized late score fusion** | Prevents DINOv2's wider cosine range from drowning out CLIP scores when combining text/image + sketch. |
| Dataset & Index | **COCO `val2017` (5,000 images)**, **embeddings-only** (`embeddings.npy`: 5.12 MB, `edge_embeddings.npy`: 3.84 MB, `metadata.json`: 1.48 MB) | Official public CDN URLs, no bundled JPEGs, hosted publicly on HF Hub with auto-download fallback. |
| Offline Indexing | **Google Colab CLI (`colab run --gpu T4`)** — 86.0 s (CLIP) + 104.9 s (DINOv2) | Fast GPU encoding; HF token stays local (download outputs, stop VM, upload locally). |
| App Stack | **Gradio** pure-Python UI managed with **`uv`** (Python 3.12) | Single command to run, built-in `Sketchpad` and `Gallery`. |
| Report | **LaTeX** (`report/main.tex` importing `report/content/*.tex`), compiled to `report/main.pdf` | Modular academic report format. |

## 2. Verification Summary

- **Colab vs. Local Score Alignment**: `"red sports car on road"` matched to **4 decimal places** (`0.2806`, `0.2680`, `0.2593`).
- **DINOv2 Edge Self-Check (Colab T4)**: Index `0` matched itself at `1.0000`.
- **Warm Query Latency (CPU, 5,000 images)**: CLIP **`15–31 ms`**, DINOv2 sketch **`81 ms`**.
- **Integrated Browser Tests**:
  - `"cute cat portrait"` → top 5 cat portraits (`0.285`–`0.269`), full metadata/source panel verified.
  - `"baseball player swinging bat"` (`31 ms`) → top 5 baseball shots (`0.329`–`0.312`), stale details cleared cleanly.
  - Freehand clock sketch (no text, `DINOv2 edge cosine`) → round clock **#5/5,000** (`0.522`), stop sign #2 (`0.555`).
  - Freehand clock sketch + `"wall clock"` (`z-score fusion`) → **9 of top 12 results are clocks** (`6.844` cuckoo clock, `6.571` round clock).

## 3. AI Tools Disclosure

- **Antigravity (Google DeepMind coding assistant)**: Architecture & SBIR trade-off research, Python implementation (`clip_encoder.py`, `app.py`, Colab scripts, tests, packager), Colab CLI orchestration & HF upload, integrated browser verification, documentation/LaTeX report, and incremental GitHub pushes.
- **Retrieval Core**: Open-source **`openai/clip-vit-base-patch32`** and **`facebook/dinov2-small`** (PyTorch + Hugging Face `transformers`) with **NumPy** cosine similarity and z-score fusion.
