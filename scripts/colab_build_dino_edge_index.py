"""Build the 5,000-image COCO val2017 DINOv2-small edge-map index on Colab (1x T4 GPU).

Each COCO image is converted to a clean black-lines-on-white-background Canny edge map
(matching the visual domain of a black-ink user sketch on a white Gradio Sketchpad),
then encoded with `facebook/dinov2-small` (384-d, L2-normalized, float16).

Ordering strictly matches `captions_val2017.json["images"]` so row `i` aligns 1-to-1
with `embeddings.npy` and `metadata.json`.

Usage:
    colab run --gpu T4 --keep --session coco-dino --timeout 300 scripts/colab_build_dino_edge_index.py
    colab download -s coco-dino /content/edge_embeddings.npy data/edge_embeddings.npy
    colab stop -s coco-dino
"""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel

DINO_MODEL = "facebook/dinov2-small"
SPLIT = "val2017"
BATCH_SIZE = 128
OUT_DIR = Path("/content")
TMP_DIR = Path("/content/coco")


def download_and_extract(url: str, dest_zip: Path, out_dir: Path) -> None:
    if not dest_zip.exists():
        print(f"Downloading {url} ...", flush=True)
        urlretrieve(url, dest_zip)
    print(f"Extracting {dest_zip.name} ...", flush=True)
    with zipfile.ZipFile(dest_zip) as zf:
        zf.extractall(out_dir)


def image_to_edge_map(img: Image.Image) -> Image.Image:
    """Convert an RGB photo to black Canny edges on a white background."""
    rgb = np.asarray(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, threshold1=80, threshold2=180)
    kernel = np.ones((3, 3), dtype=np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    # Invert so strokes are dark on white (matching Gradio Sketchpad polarity)
    sketch_like = 255 - edges
    return Image.fromarray(sketch_like).convert("RGB")


class CocoEdgeDataset(Dataset):
    def __init__(self, image_paths: list[Path], processor: AutoImageProcessor) -> None:
        self.image_paths = image_paths
        self.processor = processor

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[int, torch.Tensor]:
        img = Image.open(self.image_paths[idx]).convert("RGB")
        edge_img = image_to_edge_map(img)
        pixel_values = self.processor(images=edge_img, return_tensors="pt")["pixel_values"][0]
        return idx, pixel_values


def main() -> None:
    t0 = time.perf_counter()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | "
        f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}",
        flush=True,
    )

    img_dir = TMP_DIR / SPLIT
    ann_file = TMP_DIR / "annotations" / f"captions_{SPLIT}.json"
    if not img_dir.exists():
        download_and_extract(
            f"http://images.cocodataset.org/zips/{SPLIT}.zip",
            TMP_DIR / f"{SPLIT}.zip",
            TMP_DIR,
        )
    if not ann_file.exists():
        download_and_extract(
            "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
            TMP_DIR / "annotations_trainval2017.zip",
            TMP_DIR,
        )

    anns = json.loads(ann_file.read_text(encoding="utf-8"))
    images = anns["images"]
    paths = [img_dir / item["file_name"] for item in images]
    print(f"Prepared {len(paths)} image paths ({time.perf_counter() - t0:.1f}s).", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(DINO_MODEL)
    model = AutoModel.from_pretrained(DINO_MODEL).to(device).eval()

    loader = DataLoader(
        CocoEdgeDataset(paths, processor),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=(device == "cuda"),
    )

    dim = int(model.config.hidden_size)  # 384 for dinov2-small
    all_embs = np.zeros((len(paths), dim), dtype=np.float32)

    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
        for step, (idxs, pixels) in enumerate(loader):
            out = model(pixel_values=pixels.to(device, non_blocking=True))
            cls_feats = out.last_hidden_state[:, 0]
            cls_feats = cls_feats / cls_feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            all_embs[idxs.numpy()] = cls_feats.float().cpu().numpy()
            if (step + 1) % 5 == 0 or (step + 1) == len(loader):
                print(
                    f"Encoded edge batch {step + 1}/{len(loader)} ({time.perf_counter() - t0:.1f}s elapsed)",
                    flush=True,
                )

    out_path = OUT_DIR / "edge_embeddings.npy"
    np.save(out_path, all_embs.astype(np.float16))
    print(
        f"Saved {len(paths)} edge embeddings ({dim}-d) -> {out_path} "
        f"({out_path.stat().st_size / 1e6:.2f} MB) in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )

    # Sanity check: verify self-retrieval score on sample edge map
    sample_edge = image_to_edge_map(Image.open(paths[0]).convert("RGB"))
    inp = processor(images=sample_edge, return_tensors="pt").to(device)
    with torch.inference_mode():
        q = model(**inp).last_hidden_state[:, 0]
        q = (q / q.norm(dim=-1, keepdim=True).clamp(min=1e-12)).cpu().numpy()[0]
    scores = all_embs @ q
    top = np.argsort(scores)[::-1][:3]
    print("Self-check top-3 indices (expect index 0 first):", [(int(i), round(float(scores[i]), 4)) for i in top], flush=True)


if __name__ == "__main__":
    main()
