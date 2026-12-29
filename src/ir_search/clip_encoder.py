"""CLIP ViT-B/32 (text/image) + DINOv2-small (edge/sketch) encoders and cosine index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageFilter

MODEL_REPO = "openai/clip-vit-base-patch32"
DINO_MODEL_REPO = "facebook/dinov2-small"
HF_INDEX_REPO = "namkiett/ir-coco-val2017-clip"
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 vector (or matrix along last axis)."""
    arr = np.asarray(vec, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def zscore(scores: np.ndarray) -> np.ndarray:
    """Standardize a score vector so CLIP and DINOv2 scales combine fairly."""
    std = float(scores.std())
    if std < 1e-6:
        return np.zeros_like(scores, dtype=np.float32)
    return ((scores - float(scores.mean())) / std).astype(np.float32)


def combine_embeddings(pairs: Iterable[tuple[np.ndarray | None, float]]) -> np.ndarray | None:
    """Compute an L2-normalized weighted sum of modality embeddings."""
    total: np.ndarray | None = None
    for emb, weight in pairs:
        if emb is None or weight <= 0:
            continue
        vec = l2_normalize(emb).reshape(-1) * float(weight)
        total = vec if total is None else total + vec
    if total is None or float(np.linalg.norm(total)) < 1e-12:
        return None
    return l2_normalize(total)


def preprocess_sketch(image: Image.Image) -> Image.Image:
    """Convert a user sketch to clean dark-on-white strokes cropped tightly into a square."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(bg, rgba).convert("RGB")
    else:
        rgb = image.convert("RGB")

    gray = rgb.convert("L")
    arr = np.asarray(gray)
    # Locate drawn ink pixels (darker than near-white background)
    ys, xs = np.nonzero(arr < 240)
    if len(xs) == 0:
        return rgb

    h, w = arr.shape
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    pad = max(8, int(0.12 * max(x1 - x0, y1 - y0)))
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad), min(h, y1 + pad)

    cropped = gray.crop((x0, y0, x1, y1))
    cw, ch = cropped.size
    side = max(cw, ch)
    square = Image.new("L", (side, side), 255)
    square.paste(cropped, ((side - cw) // 2, (side - ch) // 2))
    # Slightly thicken dark strokes to match dilated Canny edge maps
    thickened = square.filter(ImageFilter.MinFilter(3))
    return thickened.convert("RGB")


class ClipEncoder:
    """Lazy-loading PyTorch CLIP encoder identical to the Colab offline indexer."""

    def __init__(self, repo_id: str = MODEL_REPO) -> None:
        self.repo_id = repo_id
        self._model = None
        self._processor = None
        self._device = "cpu"

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._processor = CLIPProcessor.from_pretrained(self.repo_id)
        self._model = CLIPModel.from_pretrained(self.repo_id).to(self._device).eval()

    def encode_text(self, text: str) -> np.ndarray:
        """Encode a single text query into a 512-d L2-normalized embedding."""
        import torch

        self._ensure_loaded()
        inputs = self._processor(text=[text.strip()], return_tensors="pt", padding=True).to(
            self._device
        )
        with torch.inference_mode():
            feats = self._model.get_text_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        return l2_normalize(feats[0].float().cpu().numpy())

    def encode_image(self, image: Image.Image) -> np.ndarray:
        """Encode a PIL image into a 512-d L2-normalized embedding."""
        import torch

        self._ensure_loaded()
        inputs = self._processor(images=image.convert("RGB"), return_tensors="pt").to(self._device)
        with torch.inference_mode():
            feats = self._model.get_image_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        return l2_normalize(feats[0].float().cpu().numpy())


class DinoEdgeEncoder:
    """Lazy-loading DINOv2-small encoder for black-on-white sketches and edge maps."""

    def __init__(self, repo_id: str = DINO_MODEL_REPO) -> None:
        self.repo_id = repo_id
        self._model = None
        self._processor = None
        self._device = "cpu"

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._processor = AutoImageProcessor.from_pretrained(self.repo_id)
        self._model = AutoModel.from_pretrained(self.repo_id).to(self._device).eval()

    def encode_sketch(self, sketch: Image.Image) -> np.ndarray:
        """Preprocess a sketch and encode it into a 384-d L2-normalized DINOv2 embedding."""
        import torch

        self._ensure_loaded()
        cleaned = preprocess_sketch(sketch)
        inputs = self._processor(images=cleaned, return_tensors="pt").to(self._device)
        with torch.inference_mode():
            out = self._model(**inputs)
        cls_feat = out.last_hidden_state[:, 0]
        return l2_normalize(cls_feat[0].float().cpu().numpy())


class ImageIndex:
    """In-memory cosine index for CLIP photo embeddings and optional DINOv2 edge embeddings."""

    def __init__(
        self,
        embeddings: np.ndarray,
        metadata: list[dict],
        edge_embeddings: np.ndarray | None = None,
    ) -> None:
        if len(embeddings) != len(metadata):
            raise ValueError(
                f"Embeddings count ({len(embeddings)}) != metadata count ({len(metadata)})"
            )
        if edge_embeddings is not None and len(edge_embeddings) != len(metadata):
            raise ValueError(
                f"Edge embeddings count ({len(edge_embeddings)}) != metadata count ({len(metadata)})"
            )
        self.embeddings = l2_normalize(embeddings)
        self.metadata = metadata
        self.edge_embeddings = (
            l2_normalize(edge_embeddings) if edge_embeddings is not None else None
        )

    @classmethod
    def load(
        cls,
        data_dir: Path = DEFAULT_DATA_DIR,
        hf_repo: str = HF_INDEX_REPO,
    ) -> "ImageIndex":
        emb_path = data_dir / "embeddings.npy"
        meta_path = data_dir / "metadata.json"
        edge_path = data_dir / "edge_embeddings.npy"

        if not emb_path.exists() or not meta_path.exists():
            from huggingface_hub import hf_hub_download

            emb_path = Path(hf_hub_download(hf_repo, "embeddings.npy", repo_type="dataset"))
            meta_path = Path(hf_hub_download(hf_repo, "metadata.json", repo_type="dataset"))

        edge_embs: np.ndarray | None = None
        if edge_path.exists():
            edge_embs = np.load(edge_path).astype(np.float32)
        else:
            try:
                from huggingface_hub import hf_hub_download

                dl = Path(hf_hub_download(hf_repo, "edge_embeddings.npy", repo_type="dataset"))
                edge_embs = np.load(dl).astype(np.float32)
            except Exception:
                edge_embs = None

        embeddings = np.load(emb_path).astype(np.float32)
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        return cls(embeddings, metadata, edge_embeddings=edge_embs)

    @property
    def categories(self) -> list[str]:
        return sorted({item.get("category", "uncategorized") for item in self.metadata})

    def _rank_scores(
        self, scores: np.ndarray, top_k: int, category: str
    ) -> list[tuple[dict, float]]:
        if category and category != "All":
            mask = np.array(
                [item.get("category", "uncategorized") == category for item in self.metadata],
                dtype=bool,
            )
            indices = np.flatnonzero(mask)
            if len(indices) == 0:
                return []
            order = indices[np.argsort(scores[indices])[::-1]]
        else:
            order = np.argsort(scores)[::-1]

        top_indices = order[: max(1, top_k)]
        return [(self.metadata[int(i)], float(scores[int(i)])) for i in top_indices]

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = 12,
        category: str = "All",
    ) -> list[tuple[dict, float]]:
        if len(self.metadata) == 0:
            return []
        q = l2_normalize(query_vec).reshape(-1)
        return self._rank_scores(self.embeddings @ q, top_k=top_k, category=category)

    def search_multimodal(
        self,
        clip_query: np.ndarray | None = None,
        sketch_query: np.ndarray | None = None,
        clip_weight: float = 1.0,
        sketch_weight: float = 1.0,
        top_k: int = 12,
        category: str = "All",
    ) -> tuple[list[tuple[dict, float]], str]:
        """Rank by CLIP, DINOv2 edge index, or z-score standardized late fusion."""
        if len(self.metadata) == 0:
            return [], "empty"

        has_clip = clip_query is not None and clip_weight > 0
        has_dino = (
            sketch_query is not None
            and sketch_weight > 0
            and self.edge_embeddings is not None
        )

        if has_clip and has_dino:
            s_clip = self.embeddings @ l2_normalize(clip_query).reshape(-1)
            s_dino = self.edge_embeddings @ l2_normalize(sketch_query).reshape(-1)
            fused = float(clip_weight) * zscore(s_clip) + float(sketch_weight) * zscore(s_dino)
            return self._rank_scores(fused, top_k=top_k, category=category), "z-score fusion"
        if has_dino:
            s_dino = self.edge_embeddings @ l2_normalize(sketch_query).reshape(-1)
            return self._rank_scores(s_dino, top_k=top_k, category=category), "DINOv2 edge cosine"
        if has_clip:
            s_clip = self.embeddings @ l2_normalize(clip_query).reshape(-1)
            return self._rank_scores(s_clip, top_k=top_k, category=category), "CLIP cosine"
        return [], "none"
