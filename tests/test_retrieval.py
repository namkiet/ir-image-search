"""Lightweight unit/smoke checks for vector math, sketch preprocessing, fusion, and ranking."""

import numpy as np
from PIL import Image, ImageDraw

from ir_search.clip_encoder import (
    ImageIndex,
    combine_embeddings,
    l2_normalize,
    preprocess_sketch,
    zscore,
)


def test_l2_normalize() -> None:
    v = np.array([3.0, 4.0], dtype=np.float32)
    normed = l2_normalize(v)
    assert np.isclose(np.linalg.norm(normed), 1.0, atol=1e-6)
    assert np.allclose(normed, [0.6, 0.8], atol=1e-6)


def test_zscore() -> None:
    s = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    z = zscore(s)
    assert np.isclose(z.mean(), 0.0, atol=1e-6)
    assert np.isclose(z.std(), 1.0, atol=1e-6)
    assert np.allclose(zscore(np.array([5.0, 5.0], dtype=np.float32)), 0.0)


def test_preprocess_sketch_crops_to_square() -> None:
    canvas = Image.new("RGB", (320, 240), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([100, 80, 180, 140], outline=(0, 0, 0), width=3)
    out = preprocess_sketch(canvas)
    assert out.mode == "RGB"
    assert out.size[0] == out.size[1]  # square canvas preserves aspect ratio
    assert out.size[0] < 320  # tightly cropped around drawn strokes


def test_combine_embeddings() -> None:
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert combine_embeddings([(None, 1.0), (a, 0.0)]) is None
    combined = combine_embeddings([(a, 1.0), (b, 1.0)])
    assert combined is not None
    assert np.isclose(np.linalg.norm(combined), 1.0, atol=1e-6)
    assert np.isclose(combined[0], combined[1], atol=1e-6)


def test_image_index_ranking_and_multimodal_fusion() -> None:
    clip_embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    edge_embs = np.array(
        [
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    meta = [
        {"title": "cat", "category": "animals", "url": "https://example.com/cat.jpg"},
        {"title": "dog", "category": "animals", "url": "https://example.com/dog.jpg"},
        {"title": "car", "category": "vehicles", "url": "https://example.com/car.jpg"},
    ]
    idx = ImageIndex(clip_embs, meta, edge_embeddings=edge_embs)

    res_clip, mode = idx.search_multimodal(clip_query=np.array([1.0, 0.0, 0.0]), top_k=2)
    assert mode == "CLIP cosine"
    assert [item["title"] for item, _ in res_clip] == ["cat", "dog"]

    res_dino, mode = idx.search_multimodal(sketch_query=np.array([1.0, 0.0]), top_k=1)
    assert mode == "DINOv2 edge cosine"
    assert res_dino[0][0]["title"] == "dog"

    # Both modalities fused: dog ranks #1 (high on both CLIP & DINOv2)
    res_fused, mode = idx.search_multimodal(
        clip_query=np.array([1.0, 0.0, 0.0]),
        sketch_query=np.array([1.0, 0.0]),
        clip_weight=1.0,
        sketch_weight=1.0,
        top_k=3,
    )
    assert mode == "z-score fusion"
    assert res_fused[0][0]["title"] == "dog"

    filtered = idx.search(np.array([1.0, 0.0, 0.0]), top_k=5, category="vehicles")
    assert len(filtered) == 1 and filtered[0][0]["title"] == "car"


if __name__ == "__main__":
    test_l2_normalize()
    test_zscore()
    test_preprocess_sketch_crops_to_square()
    test_combine_embeddings()
    test_image_index_ranking_and_multimodal_fusion()
    print("All retrieval unit checks passed.")
