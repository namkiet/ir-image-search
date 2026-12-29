# Interactive Multimodal Image Search

An interactive image retrieval interface built for the **Information Retrieval** assignment (APCS, Term 7). Users can search **5,000 COCO `val2017` images** using **text**, a **reference image upload**, a **freehand sketch**, or any **weighted combination** of all three modalities.

- **Student**: Trinh Vo Nam Kiet (`24125013`)
- **Text & Image Backbone**: **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`, PyTorch + `transformers` `CLIPProcessor`)
- **Sketch Shape Backbone**: **DINOv2-small** (`facebook/dinov2-small`) matched against inverted **Canny edge maps** of all 5,000 COCO photos, with tight stroke auto-cropping on user sketches
- **Multimodal Fusion**: Per-modality **z-score standardized late score fusion** (`w_clip * z_clip + w_sketch * z_dino`)
- **Embeddings-Only Index**: Hosted publicly on Hugging Face Hub at [`namkiett/ir-coco-val2017-clip`](https://huggingface.co/datasets/namkiett/ir-coco-val2017-clip) (`embeddings.npy` 5.12 MB + `edge_embeddings.npy` 3.84 MB + `metadata.json` 1.48 MB). No raw images are bundled; thumbnails load over HTTP from `images.cocodataset.org`.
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

Open `http://127.0.0.1:7860`. Missing index files in `data/` are downloaded automatically from [`namkiett/ir-coco-val2017-clip`](https://huggingface.co/datasets/namkiett/ir-coco-val2017-clip).

## Rebuild Offline Indexes on Google Colab (Optional)

Built on a single Colab Tesla T4 GPU (**86 s** for CLIP + **105 s** for DINOv2 edge maps):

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

Antigravity (Google DeepMind coding assistant) was used for architecture planning, SBIR method comparison, Python implementation, Colab CLI indexing orchestration, integrated browser testing, documentation, and LaTeX report drafting. All retrieval runs locally using open-source PyTorch weights.
