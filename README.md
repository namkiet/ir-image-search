# Interactive Multimodal Image Search

An interactive image retrieval interface built for the **Information Retrieval** assignment (APCS, Term 7). Users can search **5,000 COCO `val2017` images** using **text**, a **reference image upload**, a **freehand sketch**, or any **weighted combination** of all three modalities.

- **Student**: Trinh Vo Nam Kiet (`24125013`)
- **Retrieval Core**: **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`, PyTorch + `transformers` `CLIPProcessor`) with L2-normalized cosine similarity — exact same model & preprocessing used to build the offline index.
- **Embeddings-Only Index**: **5,000 COCO `val2017` images** (`embeddings.npy`: `5.12 MB` `float16`, `metadata.json`: `1.48 MB`), hosted publicly on Hugging Face Hub: [`namkiett/ir-coco-val2017-clip`](https://huggingface.co/datasets/namkiett/ir-coco-val2017-clip). No raw image files are bundled; thumbnails load over HTTP from `images.cocodataset.org` at browse time.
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

Open `http://127.0.0.1:7860`.

- If `data/embeddings.npy` or `data/metadata.json` is missing locally, the app automatically downloads them from [`namkiett/ir-coco-val2017-clip`](https://huggingface.co/datasets/namkiett/ir-coco-val2017-clip).
- On the first search query, `openai/clip-vit-base-patch32` (~605 MB) is downloaded and cached in the standard Hugging Face cache directory.

## Rebuild the Offline Index on Colab (Optional)

The 5,000-image index was built in **86 seconds** on a single Colab Tesla T4 GPU:

```bash
colab run --gpu T4 --keep --session coco-clip --timeout 300 scripts/colab_build_coco_index.py
colab download -s coco-clip /content/embeddings.npy data/embeddings.npy
colab download -s coco-clip /content/metadata.json data/metadata.json
colab stop -s coco-clip
```

A Kaggle `GPU T4 x2` notebook version is also included at `notebooks/kaggle_build_coco_index.ipynb`.

## Run Tests

```bash
uv run python tests/test_retrieval.py
```

## AI Tools Disclosure

Antigravity (Google DeepMind coding assistant) was used for architecture planning, code implementation, Colab CLI indexing orchestration, integrated browser verification, documentation, and LaTeX report drafting. The retrieval core itself uses only open-source CLIP weights and local PyTorch inference.
