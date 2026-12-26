"""Quantized ONNX CLIP ViT-B/32 encoder and cosine-similarity image index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

MODEL_REPO = "Xenova/clip-vit-base-patch32"
CLIP_IMAGE_SIZE = 224
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 vector (or matrix along last axis)."""
    arr = np.asarray(vec, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Resize, center-crop to 224x224, and normalize an image for CLIP."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    if w < h:
        new_w, new_h = CLIP_IMAGE_SIZE, max(CLIP_IMAGE_SIZE, round(h * CLIP_IMAGE_SIZE / w))
    else:
        new_w, new_h = max(CLIP_IMAGE_SIZE, round(w * CLIP_IMAGE_SIZE / h)), CLIP_IMAGE_SIZE
    resized = rgb.resize((new_w, new_h), Image.Resampling.BICUBIC)
    left = (new_w - CLIP_IMAGE_SIZE) // 2
    top = (new_h - CLIP_IMAGE_SIZE) // 2
    cropped = resized.crop((left, top, left + CLIP_IMAGE_SIZE, top + CLIP_IMAGE_SIZE))

    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    arr = (arr - CLIP_MEAN) / CLIP_STD
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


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


class ClipOnnxEncoder:
    """Lazy-loading quantized ONNX CLIP encoder using CPU Execution Provider."""

    def __init__(self, repo_id: str = MODEL_REPO) -> None:
        self.repo_id = repo_id
        self._text_session = None
        self._vision_session = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._text_session is not None:
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer

        text_path = hf_hub_download(self.repo_id, "onnx/text_model_quantized.onnx")
        vision_path = hf_hub_download(self.repo_id, "onnx/vision_model_quantized.onnx")
        tok_path = hf_hub_download(self.repo_id, "tokenizer.json")

        self._tokenizer = Tokenizer.from_file(tok_path)
        self._tokenizer.enable_truncation(max_length=77)
        self._tokenizer.enable_padding(length=77, pad_id=49407)

        providers = ["CPUExecutionProvider"]
        self._text_session = ort.InferenceSession(text_path, providers=providers)
        self._vision_session = ort.InferenceSession(vision_path, providers=providers)

    def encode_text(self, text: str) -> np.ndarray:
        """Encode a single text query into a 512-d L2-normalized embedding."""
        self._ensure_loaded()
        encoded = self._tokenizer.encode(text.strip())
        input_ids = np.array([encoded.ids], dtype=np.int64)
        feed = {"input_ids": input_ids}
        input_names = {inp.name for inp in self._text_session.get_inputs()}
        if "attention_mask" in input_names:
            feed["attention_mask"] = np.array([encoded.attention_mask], dtype=np.int64)
        outputs = self._text_session.run(None, feed)
        out_names = [o.name for o in self._text_session.get_outputs()]
        idx = out_names.index("text_embeds") if "text_embeds" in out_names else 0
        return l2_normalize(outputs[idx][0])

    def encode_image(self, image: Image.Image) -> np.ndarray:
        """Encode a PIL image (photo or sketch) into a 512-d L2-normalized embedding."""
        self._ensure_loaded()
        pixel_values = preprocess_image(image)
        input_name = self._vision_session.get_inputs()[0].name
        outputs = self._vision_session.run(None, {input_name: pixel_values})
        out_names = [o.name for o in self._vision_session.get_outputs()]
        idx = out_names.index("image_embeds") if "image_embeds" in out_names else 0
        return l2_normalize(outputs[idx][0])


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
    def load(cls, data_dir: Path = DEFAULT_DATA_DIR) -> "ImageIndex":
        embeddings = np.load(data_dir / "embeddings.npy").astype(np.float32)
        metadata = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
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
