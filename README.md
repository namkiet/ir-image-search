# Interactive Multimodal Image Search

An interactive image retrieval interface built for the **Information Retrieval** assignment (APCS, Term 7). Users can search a catalog of curated public images using **text**, a **reference image upload**, a **freehand sketch**, or any **weighted combination** of all three modalities.

- **Student**: Trinh Vo Nam Kiet (`24125013`)
- **Retrieval Core**: Quantized ONNX **CLIP ViT-B/32** (`Xenova/clip-vit-base-patch32`) via `onnxruntime`, `tokenizers`, `pillow`, and `numpy` (cosine similarity over L2-normalized embeddings).
- **Index Strategy**: Embeddings-only (`data/embeddings.npy` + `data/metadata.json`). Images are not bundled in the repository; thumbnails load over HTTPS at query time.
- **UI**: Pure-Python **Gradio** interface with built-in sketchpad and gallery browser.

## Setup

Requires [`uv`](https://docs.astral.sh/uv/) (Python 3.12 is downloaded automatically if needed):

```bash
uv sync
```

## Run the Search Interface

```bash
uv run python -m ir_search.app
```

Open the local URL printed in the terminal (default: `http://127.0.0.1:7860`).

On first query, the quantized ONNX CLIP models (`~150–170 MB`) are downloaded and cached automatically in the standard Hugging Face cache directory.

## Rebuild the Embeddings Index (Optional)

The repository already ships with precomputed `data/embeddings.npy` and `data/metadata.json`. To rebuild from scratch:

```bash
uv run python scripts/build_index.py
```

## Run Tests

```bash
uv run python tests/test_retrieval.py
```

## AI Tools Disclosure

Antigravity (Google DeepMind coding assistant) was used to assist with architecture planning, code implementation, testing in the integrated browser, documentation, and LaTeX report drafting. The retrieval core itself uses only open-source CLIP weights and local ONNX Runtime inference.
