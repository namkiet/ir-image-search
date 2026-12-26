"""Build a large embeddings-only COCO CLIP index on Kaggle (2x T4 GPU).

Uses `openai/clip-vit-base-patch32` so the resulting 512-d vectors align with
the local quantized ONNX encoder (`Xenova/clip-vit-base-patch32`).

Quick start on Kaggle:
1. Create a new notebook with Accelerator = "GPU T4 x2" and Internet = ON.
2. Paste and run this script.
3. Download `/kaggle/working/embeddings.npy` and `/kaggle/working/metadata.json`
   and copy them into this repo's `data/` folder.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPProcessor

MODEL_NAME = "openai/clip-vit-base-patch32"
SPLIT = "val2017"  # 5,000 images (~1 GB zip, ~5 MB float16 embeddings)
BATCH_SIZE = 128
WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/kaggle/temp/coco")


def download_and_extract(url: str, dest_zip: Path, out_dir: Path) -> None:
    if not dest_zip.exists():
        print(f"Downloading {url} ...")
        urlretrieve(url, dest_zip)
    print(f"Extracting {dest_zip.name} ...")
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
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODEL_NAME} on {device} (GPUs: {torch.cuda.device_count()})...")
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()

    vision_fn = model.get_image_features
    if torch.cuda.device_count() > 1:
        class ImageEncoder(torch.nn.Module):
            def __init__(self, m: CLIPModel) -> None:
                super().__init__()
                self.m = m

            def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
                return self.m.get_image_features(pixel_values=pixel_values)

        encoder = torch.nn.DataParallel(ImageEncoder(model))
        vision_fn = encoder

    ds = CocoImageDataset(paths, processor)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    all_embs = np.zeros((len(images), 512), dtype=np.float32)
    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
        for step, (idxs, pixels) in enumerate(loader):
            feats = vision_fn(pixels.to(device, non_blocking=True))
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            all_embs[idxs.numpy()] = feats.float().cpu().numpy()
            if (step + 1) % 10 == 0 or (step + 1) == len(loader):
                print(f"Encoded batch {step + 1}/{len(loader)}")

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

    emb_out = WORK_DIR / "embeddings.npy"
    meta_out = WORK_DIR / "metadata.json"
    np.save(emb_out, all_embs.astype(np.float16))
    meta_out.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")

    print(
        f"Done! {len(metadata)} images -> {emb_out} ({emb_out.stat().st_size / 1e6:.2f} MB), "
        f"{meta_out} ({meta_out.stat().st_size / 1e6:.2f} MB)."
    )


if __name__ == "__main__":
    main()
