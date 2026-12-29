"""Build the 5,000-image COCO val2017 embeddings-only CLIP index on Colab (1x T4 GPU).

Usage (via Colab CLI, keeping VM alive to download outputs safely without sending HF_TOKEN):
    colab run --gpu T4 --keep --session coco-clip --timeout 300 scripts/colab_build_coco_index.py
    colab download -s coco-clip /content/embeddings.npy data/embeddings.npy
    colab download -s coco-clip /content/metadata.json data/metadata.json
    colab stop -s coco-clip
"""

from __future__ import annotations

import json
import os
import time
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPProcessor

MODEL_NAME = "openai/clip-vit-base-patch32"
HF_REPO = "namkiett/ir-coco-val2017-clip"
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


class CocoImageDataset(Dataset):
    def __init__(self, image_paths: list[Path], processor: CLIPProcessor) -> None:
        self.image_paths = image_paths
        self.processor = processor

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[int, torch.Tensor]:
        img = Image.open(self.image_paths[idx]).convert("RGB")
        pixel_values = self.processor(images=img, return_tensors="pt")["pixel_values"][0]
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
    captions_by_id: dict[int, str] = {}
    for ann in anns["annotations"]:
        captions_by_id.setdefault(ann["image_id"], ann["caption"].strip())

    images = anns["images"]
    paths = [img_dir / item["file_name"] for item in images]
    print(f"Loaded {len(images)} images and {len(captions_by_id)} captions ({time.perf_counter() - t0:.1f}s).", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()

    loader = DataLoader(
        CocoImageDataset(paths, processor),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=(device == "cuda"),
    )

    all_embs = np.zeros((len(images), 512), dtype=np.float32)
    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
        for step, (idxs, pixels) in enumerate(loader):
            feats = model.get_image_features(pixel_values=pixels.to(device, non_blocking=True))
            # Support both Tensor (transformers 4.x) and BaseModelOutputWithPooling (5.x)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            all_embs[idxs.numpy()] = feats.float().cpu().numpy()
            if (step + 1) % 5 == 0 or (step + 1) == len(loader):
                print(
                    f"Encoded batch {step + 1}/{len(loader)} ({time.perf_counter() - t0:.1f}s elapsed)",
                    flush=True,
                )

    metadata = []
    for i, item in enumerate(images):
        fname = item["file_name"]
        img_id = item["id"]
        metadata.append(
            {
                "id": i,
                "title": captions_by_id.get(img_id, fname)[:100],
                "category": "coco",
                "url": item.get("coco_url", f"http://images.cocodataset.org/{SPLIT}/{fname}"),
                "page_url": item.get("flickr_url") or item.get("coco_url", ""),
                "width": item.get("width", 0),
                "height": item.get("height", 0),
                "source": f"COCO {SPLIT}",
            }
        )

    emb_out = OUT_DIR / "embeddings.npy"
    meta_out = OUT_DIR / "metadata.json"
    np.save(emb_out, all_embs.astype(np.float16))
    meta_out.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")

    print(
        f"Saved {len(metadata)} embeddings -> {emb_out} ({emb_out.stat().st_size / 1e6:.2f} MB), "
        f"{meta_out} ({meta_out.stat().st_size / 1e6:.2f} MB) in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )

    # Quick sanity check
    inputs = processor(text=["red sports car on road"], return_tensors="pt", padding=True).to(device)
    with torch.inference_mode():
        q = model.get_text_features(**inputs)
        if not isinstance(q, torch.Tensor):
            q = q.pooler_output
        q = (q / q.norm(dim=-1, keepdim=True).clamp(min=1e-12)).cpu().numpy()[0]
    scores = all_embs @ q
    for rank, idx in enumerate(np.argsort(scores)[::-1][:5], 1):
        print(f"Top {rank}: {scores[idx]:.4f} | {metadata[idx]['title']}", flush=True)

    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)
        api.create_repo(HF_REPO, repo_type="dataset", exist_ok=True, private=False)
        for fname in ("embeddings.npy", "metadata.json"):
            api.upload_file(
                path_or_fileobj=str(OUT_DIR / fname),
                path_in_repo=fname,
                repo_id=HF_REPO,
                repo_type="dataset",
            )
        print(f"Uploaded to https://huggingface.co/datasets/{HF_REPO}", flush=True)


if __name__ == "__main__":
    main()
