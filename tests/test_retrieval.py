"""Lightweight unit checks for vector math, sketch preprocessing, fusion, and ranking."""

import numpy as np
from PIL import Image, ImageDraw

from ir_search.clip_encoder import (
    ImageIndex,
    combine_embeddings,
    l2_normalize,
    preprocess_sketch,
)


def test_l2_normalize() -> None:
    v = np.array([3.0, 4.0], dtype=np.float32)
    normed = l2_normalize(v)
    assert np.isclose(np.linalg.norm(normed), 1.0, atol=1e-6)
    assert np.allclose(normed, [0.6, 0.8], atol=1e-6)


def test_preprocess_sketch_crops_to_square_preserving_color() -> None:
    canvas = Image.new("RGB", (320, 240), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([100, 80, 180, 140], outline=(220, 40, 40), width=4)
    out = preprocess_sketch(canvas)
    assert out.mode == "RGB"
    assert out.size[0] == out.size[1]
    assert out.size[0] < 320
    # Color preserved for CLIP (red channel > blue channel on stroke pixels)
    arr = np.asarray(out)
    assert int(arr[:, :, 0].mean()) > int(arr[:, :, 2].mean())


def test_combine_embeddings() -> None:
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert combine_embeddings([(None, 1.0), (a, 0.0)]) is None
    combined = combine_embeddings([(a, 1.0), (b, 1.0)])
    assert combined is not None
    assert np.isclose(np.linalg.norm(combined), 1.0, atol=1e-6)
    assert np.isclose(combined[0], combined[1], atol=1e-6)


def test_image_index_ranking_and_filter() -> None:
    embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    meta = [
        {"title": "cat", "category": "animals", "url": "https://example.com/cat.jpg"},
        {"title": "dog", "category": "animals", "url": "https://example.com/dog.jpg"},
        {"title": "car", "category": "vehicles", "url": "https://example.com/car.jpg"},
    ]
    idx = ImageIndex(embs, meta)
    res = idx.search(np.array([1.0, 0.0, 0.0]), top_k=2)
    assert [item["title"] for item, _ in res] == ["cat", "dog"]
    assert res[0][1] > res[1][1]

    filtered = idx.search(np.array([1.0, 0.0, 0.0]), top_k=5, category="vehicles")
    assert len(filtered) == 1 and filtered[0][0]["title"] == "car"


if __name__ == "__main__":
    test_l2_normalize()
    test_preprocess_sketch_crops_to_square_preserving_color()
    test_combine_embeddings()
    test_image_index_ranking_and_filter()
    print("All retrieval unit checks passed.")
