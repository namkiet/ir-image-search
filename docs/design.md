# Design Specification — Interactive Image Search System

- **Course**: Information Retrieval (APCS, Term 7)
- **Assignment**: Develop Interactive Interface for Image/Video Search
- **Opened**: Wednesday, 2 December 2026, 12:00 AM
- **Due**: Thursday, 31 December 2026, 11:59 PM
- **Student**: Trinh Vo Nam Kiet (`24125013`)
- **Repository**: `https://github.com/namkiet/ir-image-search` (public)

## 1. Assignment Requirements

1. Interactive interface to search for **images or videos**.
2. Users can submit a query and browse the results (text, sketch, or combination of text and sketch/image).
3. Disclose any AI tools used and what they were used for.
4. State the open-source libraries / APIs used for the retrieval core.
5. Submission: single ZIP named `24125013.zip` containing:
   - Source code with setup and run instructions (`README.md`)
   - Video demo showing query entry and result browsing
   - Short report (LaTeX in `report/`, compiled to PDF) explaining what the system does, how to use it, AI tools used, and the retrieval core.

## 2. Architecture Decisions

| Decision | Choice | Why |
| :--- | :--- | :--- |
| Media & Modalities | **Image search** with **Text + Reference Image upload + Sketch canvas** (combined weighted multimodal query) | Covers all core query types suggested by the assignment in a single unified vector space. |
| Retrieval Core | **Quantized ONNX CLIP ViT-B/32** (`Xenova/clip-vit-base-patch32` via `onnxruntime`, `tokenizers`, `pillow`, `numpy`) | Real cross-modal text/image/sketch embeddings with cosine similarity; ~3x smaller than PyTorch CPU and avoids Python 3.14 wheel issues. |
| Index Strategy | **Embeddings-only** (`data/embeddings.npy` + `data/metadata.json`) — ships with 216 verified Wikimedia Commons URLs (~560 KB), and supports drop-in **COCO `val2017` (5,000 URLs, ~5 MB float16)** built offline on Kaggle 2× T4 GPU via `scripts/kaggle_build_coco_index.py` | Keeps repo and ZIP tiny while enabling fast scale-up to thousands of images loaded over HTTPS at browse time. |
| App Stack | **Gradio** pure-Python UI managed with **`uv`** (Python 3.12) | Single command to install and run, built-in `ImageEditor` sketchpad and `Gallery` result browser. |
| Report | **LaTeX** (`report/main.tex` importing `report/content/*.tex`), compiled to `report/main.pdf` | Clean academic report format requested by the user. |
| Version Control | Git + GitHub (`namkiet/ir-image-search`), **small incremental commits pushed step by step** | Clean development history for each component. |

## 3. Disk Usage Estimate

- Python 3.12 venv (`gradio`, `onnxruntime`, `tokenizers`, `numpy`, `pillow`, `huggingface-hub`, `requests`): ~350–450 MB
- Cached quantized ONNX CLIP weights (`Xenova/clip-vit-base-patch32`): ~150–170 MB
- Precomputed index (`data/embeddings.npy` + `data/metadata.json`): ~400–600 KB
- Source ZIP (excluding `.venv/` and Hugging Face cache): **< 3 MB** (with compiled PDF)

## 4. Planned Repository Layout

```text
.
├── docs/
│   ├── design.md            # This document
│   └── demo-script.md       # Step-by-step script for recording the video demo
├── scripts/
│   ├── build_index.py       # Fetches verified public URLs, computes CLIP ONNX embeddings
│   └── package_zip.py       # Builds 24125013.zip excluding venv/cache/temp files
├── src/
│   └── ir_search/
│       ├── __init__.py
│       ├── clip_onnx.py     # Quantized ONNX CLIP text + image encoder & cosine search
│       └── app.py           # Gradio multimodal search interface
├── data/
│   ├── metadata.json        # Catalog of verified image URLs, titles, categories, sources
│   └── embeddings.npy       # L2-normalized Float32 CLIP embeddings (N x 512)
├── tests/
│   └── test_retrieval.py    # Lightweight smoke & vector-math checks
├── report/
│   ├── main.tex             # Entry point importing content/*.tex
│   ├── figures/             # Screenshots captured from browser testing
│   └── content/             # Modular LaTeX sections
├── pyproject.toml
├── .gitignore
└── README.md
```

## 5. AI Tools Disclosure

- **Antigravity (Google DeepMind coding assistant)**: Used to brainstorm architecture decisions, write source code (CLIP ONNX wrapper, indexing script, Gradio UI, tests), draft the LaTeX report and documentation, test the running interface in the integrated browser, and manage incremental GitHub commits.
- **Retrieval Core**: Open-source **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`, quantized ONNX export `Xenova/clip-vit-base-patch32`) executed locally via **ONNX Runtime** and **Hugging Face Tokenizers** with **NumPy** cosine similarity. No proprietary search API is used.
