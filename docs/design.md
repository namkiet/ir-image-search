# Design Specification — Interactive Image Search System

- **Course**: Information Retrieval (APCS, Term 7)
- **Assignment**: Develop Interactive Interface for Image/Video Search
- **Opened**: Wednesday, 2 December 2026, 12:00 AM
- **Due**: Thursday, 31 December 2026, 11:59 PM
- **Student**: Trinh Vo Nam Kiet (`24125013`)
- **GitHub Repository**: `https://github.com/namkiet/ir-image-search` (public)
- **HF Index Repository**: `https://huggingface.co/datasets/namkiett/ir-coco-val2017-clip` (public)

## 1. Assignment Requirements

1. Interactive interface to search for **images or videos**.
2. Users can submit a query and browse the results (text, sketch, or combination of text and sketch/image).
3. Disclose any AI tools used and what they were used for.
4. State the open-source libraries / APIs used for the retrieval core.
5. Submission: single ZIP named `24125013.zip` containing source code + setup instructions, video demo, and short report (`report/main.pdf`).

## 2. Final Architecture Decisions

| Decision | Choice | Why |
| :--- | :--- | :--- |
| Media & Modalities | **Image search** with **Text + Reference Image upload + Sketch canvas** (weighted multimodal fusion) | Covers all query modalities suggested by the assignment in a single shared vector space. |
| Retrieval Core | **PyTorch `openai/clip-vit-base-patch32`** (`transformers` `CLIPModel` + `CLIPProcessor`) | **Exact 100% alignment** between offline GPU indexing and local inference (switched from quantized ONNX to eliminate quantization/preprocessing drift). |
| Sketch Retrieval | **Zero-shot CLIP SBIR** (flatten transparency onto white, ignore blank canvas, encode with `CLIPModel.get_image_features`) | Zero extra model/disk; handles colored shapes & sketch+text combos cleanly. |
| Dataset & Index | **COCO `val2017` (5,000 images)**, **embeddings-only** (`float16` `embeddings.npy`: 5.12 MB + `metadata.json`: 1.48 MB) | Official public CDN URLs (`images.cocodataset.org`), real human captions, no bundled JPEGs, hosted publicly on HF Hub (`namkiett/ir-coco-val2017-clip`) with auto-download fallback. |
| Offline Indexing | **Google Colab CLI (`colab run --gpu T4`)** running `scripts/colab_build_coco_index.py` (86.0 s total) | Fast GPU encoding with zero local CUDA driver mismatch; HF token stayed local (downloaded index, stopped VM, uploaded locally). |
| App Stack | **Gradio** pure-Python UI managed with **`uv`** (Python 3.12) | Single command to run, built-in `Sketchpad` and `Gallery`. |
| Report | **LaTeX** (`report/main.tex` importing `report/content/*.tex`), compiled to `report/main.pdf` | Modular academic report format. |

## 3. Verification Summary

- **Colab vs. Local Score Alignment**: Query `"red sports car on road"` matched to **4 decimal places** (`0.2806`, `0.2680`, `0.2593`).
- **Latency (CPU, 5,000 images)**: Cold-start query `~9–10 s` (one-time weight load); warm queries **`15–31 ms`**.
- **Integrated Browser**: Verified initial 12 COCO thumbnails, `"cute cat portrait"` (`0.2845`), details panel metadata/source links, `"baseball player swinging bat"` (`0.3285`, `31 ms`), and clean details reset on new queries with zero broken images.

## 4. AI Tools Disclosure

- **Antigravity (Google DeepMind coding assistant)**: Used for architecture design, writing Python code (`clip_encoder.py`, `app.py`, `colab_build_coco_index.py`, tests, packager), running Colab CLI indexing & Hugging Face upload, testing in the integrated browser, drafting documentation/LaTeX report, and managing incremental GitHub commits.
- **Retrieval Core**: Open-source **`openai/clip-vit-base-patch32`** (PyTorch + Hugging Face `transformers`) with **NumPy** cosine similarity. No proprietary search API is used.
