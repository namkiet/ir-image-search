"""CLIP ViT-B/32 encoder (PyTorch + transformers, exact match with Kaggle) and cosine index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

MODEL_REPO = "openai/clip-vit-base-patch32"
HF_INDEX_REPO = "namkiett/ir-coco-val2017-clip"
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 vector (or matrix along last axis)."""
    arr = np.asarray(vec, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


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


class ClipEncoder:
    """Lazy-loading PyTorch CLIP encoder identical to the Kaggle offline indexer."""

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
        """Encode a PIL image (photo or sketch) into a 512-d L2-normalized embedding."""
        import torch

        self._ensure_loaded()
        inputs = self._processor(images=image.convert("RGB"), return_tensors="pt").to(self._device)
        with torch.inference_mode():
            feats = self._model.get_image_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        return l2_normalize(feats[0].float().cpu().numpy())


class ImageIndex:
    """In-memory cosine-similarity index backed by embeddings.npy and metadata.json."""

    def __init__(self, embeddings: np.ndarray, metadata: list[dict]) -> None:
        if len(embeddings) != len(metadata):
            raise ValueError(
                f"Embeddings count ({len(embeddings)}) != metadata count ({len(metadata)})"
            )
        self.embeddings = l2_normalize(embeddings)
        self.metadata = metadata

    @classmethod
    def load(
        cls,
        data_dir: Path = DEFAULT_DATA_DIR,
        hf_repo: str = HF_INDEX_REPO,
    ) -> "ImageIndex":
        emb_path = data_dir / "embeddings.npy"
        meta_path = data_dir / "metadata.json"
        if not emb_path.exists() or not meta_path.exists():
            from huggingface_hub import hf_hub_download

            emb_path = Path(hf_hub_download(hf_repo, "embeddings.npy", repo_type="dataset"))
            meta_path = Path(hf_hub_download(hf_repo, "metadata.json", repo_type="dataset"))
        embeddings = np.load(emb_path).astype(np.float32)
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        return cls(embeddings, metadata)

    @property
    def categories(self) -> list[str]:
        return sorted({item.get("category", "uncategorized") for item in self.metadata})

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = 12,
        category: str = "All",
    ) -> list[tuple[dict, float]]:
        if len(self.metadata) == 0:
            return []
        q = l2_normalize(query_vec).reshape(-1)
        scores = self.embeddings @ q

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
