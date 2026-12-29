"""Benchmark all 4 zero-training SBIR methods on Colab T4 GPU.

Query set : 200 real human freehand sketches from Google Quick, Draw!
            (10 classes x 20 sketches each, rendered black-on-white 224x224).
Gallery   : All 5,000 COCO val2017 images with ground-truth object labels
            from `instances_val2017.json`.

Methods compared:
  1. DINOv2-small + Canny edge maps (ours)
  2. Edge-Map CLIP (CLIP ViT-B/32 on inverted Canny edge maps)
  3. Zero-shot CLIP (raw sketch vs. CLIP photo embeddings)
  4. Classical Edge + HOG (SHoG-style Canny + OpenCV HOG descriptor)

Also compares CPU warm single-query latency (simulated on Colab CPU) and exact index sizes.

Usage:
    colab run --gpu T4 --timeout 360 scripts/colab_benchmark_sbir.py
"""

from __future__ import annotations

import json
import time
import urllib.parse
import zipfile
from collections import defaultdict
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

CLASSES = [
    "cat",
    "dog",
    "bicycle",
    "bus",
    "airplane",
    "clock",
    "chair",
    "cup",
    "umbrella",
    "banana",
]
SKETCHES_PER_CLASS = 20
BATCH_SIZE = 128
SPLIT = "val2017"
TMP_DIR = Path("/content/bench")
QD_BASE = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap"


def download_and_extract(url: str, dest_zip: Path, out_dir: Path) -> None:
    if not dest_zip.exists():
        print(f"Downloading {url} ...", flush=True)
        urlretrieve(url, dest_zip)
    print(f"Extracting {dest_zip.name} ...", flush=True)
    with zipfile.ZipFile(dest_zip) as zf:
        zf.extractall(out_dir)


def image_to_edge_map(img: Image.Image) -> Image.Image:
    rgb = np.asarray(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, threshold1=80, threshold2=180)
    edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)
    return Image.fromarray(255 - edges).convert("RGB")


def quickdraw_to_pil(bitmap_28: np.ndarray, size: int = 224) -> Image.Image:
    """Render a 28x28 Quick, Draw! bitmap as black strokes on white, padded & thickened."""
    inv = 255 - bitmap_28.reshape(28, 28).astype(np.uint8)
    # Slight pad so strokes don't touch image border (matches preprocess_sketch 12% margin)
    padded = np.pad(inv, pad_width=4, mode="constant", constant_values=255)
    img = Image.fromarray(padded).resize((size, size), Image.Resampling.BICUBIC)
    # Crisp dark strokes on pure white background
    arr = np.asarray(img)
    arr = np.where(arr < 200, np.clip(arr.astype(np.int16) - 40, 0, 255), 255).astype(np.uint8)
    out = Image.fromarray(arr).filter(ImageFilter.MinFilter(3))
    return out.convert("RGB")


def compute_hog_vector(gray_or_rgb: Image.Image, hog: cv2.HOGDescriptor) -> np.ndarray:
    arr = np.asarray(gray_or_rgb.convert("L").resize((128, 128), Image.Resampling.BOX))
    vec = hog.compute(arr).reshape(-1).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-12)


def l2_norm(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def eval_metrics(
    gallery_embs: np.ndarray,
    query_embs: np.ndarray,
    query_labels: list[str],
    img_labels: list[set[str]],
    k_p: int = 10,
    k_r: int = 50,
    k_map: int = 100,
) -> dict[str, float]:
    """Compute P@10, R@50, mAP@100, and Hit@1 across all queries."""
    scores = query_embs @ gallery_embs.T  # (Q, N)
    p10_list, r50_list, map_list, hit1_list = [], [], [], []
    class_counts = defaultdict(int)
    for labs in img_labels:
        for c in labs:
            class_counts[c] += 1

    for qi, q_cls in enumerate(query_labels):
        order = np.argsort(scores[qi])[::-1]
        rels = np.array([1 if q_cls in img_labels[i] else 0 for i in order[:k_map]], dtype=np.float32)
        total_rel = max(1, class_counts[q_cls])

        hit1_list.append(float(rels[0]))
        p10_list.append(float(rels[:k_p].sum() / k_p))
        r50_list.append(float(rels[:k_r].sum() / total_rel))

        # AP@k_map
        cumsum = np.cumsum(rels)
        ranks = np.arange(1, len(rels) + 1, dtype=np.float32)
        hits = rels.sum()
        if hits > 0:
            ap = float((cumsum / ranks * rels).sum() / min(total_rel, k_map))
        else:
            ap = 0.0
        map_list.append(ap)

    return {
        "Hit@1": float(np.mean(hit1_list)),
        "P@10": float(np.mean(p10_list)),
        "R@50": float(np.mean(r50_list)),
        "mAP@100": float(np.mean(map_list)),
    }


class PathDataset(Dataset):
    def __init__(self, paths: list[Path], processor, use_edge: bool) -> None:
        self.paths = paths
        self.processor = processor
        self.use_edge = use_edge

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.use_edge:
            img = image_to_edge_map(img)
        return idx, self.processor(images=img, return_tensors="pt")["pixel_values"][0]


def main() -> None:
    t0 = time.perf_counter()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if device == 'cuda' else 'none'}", flush=True)

    # 1. Download COCO val2017 + instances_val2017.json
    img_dir = TMP_DIR / SPLIT
    inst_file = TMP_DIR / "annotations" / f"instances_{SPLIT}.json"
    if not img_dir.exists():
        download_and_extract(f"http://images.cocodataset.org/zips/{SPLIT}.zip", TMP_DIR / f"{SPLIT}.zip", TMP_DIR)
    if not inst_file.exists():
        download_and_extract("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", TMP_DIR / "annotations_trainval2017.zip", TMP_DIR)

    inst = json.loads(inst_file.read_text(encoding="utf-8"))
    cat_id_to_name = {c["id"]: c["name"] for c in inst["categories"]}
    images = inst["images"]
    img_id_to_idx = {it["id"]: idx for idx, it in enumerate(images)}
    paths = [img_dir / it["file_name"] for it in images]

    img_labels: list[set[str]] = [set() for _ in images]
    for ann in inst["annotations"]:
        cname = cat_id_to_name.get(ann["category_id"])
        if cname in CLASSES:
            img_labels[img_id_to_idx[ann["image_id"]]].add(cname)

    counts = {c: sum(1 for labs in img_labels if c in labs) for c in CLASSES}
    print(f"COCO val2017 gallery={len(images)} | GT counts per class: {counts}", flush=True)

    # 2. Download Quick, Draw! sketches (20 real human sketches per class)
    sketches: list[Image.Image] = []
    q_labels: list[str] = []
    rng = np.random.default_rng(42)
    for cls in CLASSES:
        npy_path = TMP_DIR / f"qd_{cls}.npy"
        if not npy_path.exists():
            url = f"{QD_BASE}/{urllib.parse.quote(cls)}.npy"
            print(f"Fetching Quick, Draw! class: {cls} ...", flush=True)
            urlretrieve(url, npy_path)
        arr = np.load(npy_path, mmap_mode="r")
        pick = rng.choice(len(arr), size=SKETCHES_PER_CLASS, replace=False)
        for i in pick:
            sketches.append(quickdraw_to_pil(arr[i]))
            q_labels.append(cls)
    print(f"Loaded {len(sketches)} Quick, Draw! sketches ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 3. Load precomputed CLIP photo + DINOv2 edge embeddings from HF Hub (skip re-encoding!)
    from huggingface_hub import hf_hub_download

    hf_repo = "namkiett/ir-coco-val2017-clip"
    clip_photo_embs = l2_norm(np.load(hf_hub_download(hf_repo, "embeddings.npy", repo_type="dataset")).astype(np.float32))
    dino_edge_embs = l2_norm(np.load(hf_hub_download(hf_repo, "edge_embeddings.npy", repo_type="dataset")).astype(np.float32))
    print(f"Loaded precomputed CLIP {clip_photo_embs.shape} + DINOv2 {dino_edge_embs.shape} from HF ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 4. Encode CLIP edge gallery + sketches with CLIP
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()

    loader = DataLoader(PathDataset(paths, clip_proc, use_edge=True), batch_size=BATCH_SIZE, num_workers=2, pin_memory=True)
    clip_edge_embs = np.zeros((len(paths), 512), dtype=np.float32)
    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
        for step, (idxs, pixels) in enumerate(loader):
            f = clip_model.get_image_features(pixel_values=pixels.to(device, non_blocking=True))
            if not isinstance(f, torch.Tensor):
                f = f.pooler_output
            clip_edge_embs[idxs.numpy()] = l2_norm(f.float().cpu().numpy())
            if (step + 1) % 10 == 0 or (step + 1) == len(loader):
                print(f"CLIP edge batch {step + 1}/{len(loader)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    clip_sketch_embs = np.zeros((len(sketches), 512), dtype=np.float32)
    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
        for start in range(0, len(sketches), 64):
            batch = sketches[start : start + 64]
            inp = clip_proc(images=batch, return_tensors="pt").to(device)
            f = clip_model.get_image_features(**inp)
            if not isinstance(f, torch.Tensor):
                f = f.pooler_output
            clip_sketch_embs[start : start + len(batch)] = l2_norm(f.float().cpu().numpy())

    # 5. Encode sketches with DINOv2-small
    del clip_model
    torch.cuda.empty_cache()
    dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    dino_model = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()

    dino_sketch_embs = np.zeros((len(sketches), 384), dtype=np.float32)
    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
        for start in range(0, len(sketches), 64):
            batch = sketches[start : start + 64]
            inp = dino_proc(images=batch, return_tensors="pt").to(device)
            f = dino_model(**inp).last_hidden_state[:, 0]
            dino_sketch_embs[start : start + len(batch)] = l2_norm(f.float().cpu().numpy())
    print(f"Encoded DINOv2 sketches ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 6. Classical Canny + HOG (SHoG-style)
    hog = cv2.HOGDescriptor((128, 128), (32, 32), (16, 16), (16, 16), 9)
    hog_dim = len(compute_hog_vector(sketches[0], hog))
    hog_gallery = np.zeros((len(paths), hog_dim), dtype=np.float32)
    for i, p in enumerate(paths):
        hog_gallery[i] = compute_hog_vector(image_to_edge_map(Image.open(p).convert("RGB")), hog)
        if (i + 1) % 1000 == 0:
            print(f"HOG gallery {i + 1}/{len(paths)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    hog_queries = np.vstack([compute_hog_vector(s, hog) for s in sketches])
    print(f"Encoded HOG gallery dim={hog_dim} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 6. Compute exact metrics for all 4 methods
    results = {
        "DINOv2-small + Canny": eval_metrics(dino_edge_embs, dino_sketch_embs, q_labels, img_labels),
        "Edge-Map CLIP": eval_metrics(clip_edge_embs, clip_sketch_embs, q_labels, img_labels),
        "Zero-shot CLIP (raw)": eval_metrics(clip_photo_embs, clip_sketch_embs, q_labels, img_labels),
        "Edge + HOG (SHoG)": eval_metrics(hog_gallery, hog_queries, q_labels, img_labels),
    }

    print("\n=== REAL SBIR BENCHMARK: 200 Quick,Draw! sketches x 5,000 COCO val2017 ===", flush=True)
    for name, m in results.items():
        dim = {"DINOv2-small + Canny": 384, "Edge-Map CLIP": 512, "Zero-shot CLIP (raw)": 512, "Edge + HOG (SHoG)": hog_dim}[name]
        idx_mb = 5000 * dim * 2 / 1e6  # float16 size
        print(
            f"{name:22s} | Hit@1={m['Hit@1']*100:5.1f}% | P@10={m['P@10']*100:5.1f}% | "
            f"R@50={m['R@50']*100:5.1f}% | mAP@100={m['mAP@100']*100:5.2f}% | fp16={idx_mb:.2f} MB",
            flush=True,
        )

    # Also measure single-query HOG time on CPU
    t_h = time.perf_counter()
    for s in sketches[:50]:
        _ = (hog_gallery @ compute_hog_vector(s, hog))
    hog_ms = (time.perf_counter() - t_h) * 1000 / 50
    print(f"\nHOG CPU single-query avg: {hog_ms:.2f} ms | Total benchmark time: {time.perf_counter() - t0:.1f}s", flush=True)

    # Save structured JSON
    Path("/content/bench_results.json").write_text(
        json.dumps({"results": results, "hog_dim": hog_dim, "hog_ms": hog_ms}, indent=2),
        encoding="utf-8",
    )
    print("JSON_RESULT:", json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
