"""Build (or resume) embeddings-only CLIP ONNX index from verified Wikimedia Commons URLs.

Usage:
    uv run python scripts/build_index.py --per-category 18
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from ir_search.clip_onnx import ClipOnnxEncoder, l2_normalize

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "IR-Image-Search-Assignment/0.1 (APCS student project; contact: local)"
ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}

CATEGORY_QUERIES: dict[str, list[str]] = {
    "animals": ["domestic cat", "golden retriever dog", "african elephant", "bengal tiger", "eagle flying"],
    "nature": ["mountain lake landscape", "waterfall forest", "sahara desert dunes", "ocean sunset", "autumn forest path"],
    "architecture": ["eiffel tower paris", "taj mahal", "japanese temple pagoda", "modern skyscraper glass", "suspension bridge"],
    "food": ["neapolitan pizza", "sushi platter", "ramen bowl", "hamburger fries", "latte art coffee", "chocolate cake"],
    "vehicles": ["sports car red", "commercial airplane flying", "steam locomotive train", "sailboat ocean", "racing bicycle"],
    "sports": ["soccer football match", "basketball court game", "tennis player", "alpine skiing", "ocean surfing wave"],
    "cities": ["tokyo night street", "venice canal gondola", "new york skyline", "london red bus", "santorini greece"],
    "music": ["acoustic guitar", "grand piano keys", "violin instrument", "drum kit stage", "saxophone jazz"],
    "plants": ["sunflower field", "cherry blossom tree", "desert cactus", "bonsai tree", "red rose macro"],
    "science": ["spiral galaxy hubble", "rocket launch space", "wind turbine farm", "solar panel array", "telescope observatory"],
    "objects": ["vintage camera lens", "mechanical wristwatch", "lighthouse coast", "hot air balloon", "old library books"],
    "art": ["van gogh painting", "marble sculpture", "street art mural", "stained glass window", "pottery vase"],
}


def search_commons(session: requests.Session, query: str, limit: int = 12) -> list[dict]:
    """Query Wikimedia Commons for bitmap photos with 640px thumbnails (with 429 retry)."""
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrnamespace": 6,
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrlimit": limit,
        "prop": "imageinfo",
        "iiprop": "url|mime|size",
        "iiurlwidth": 640,
    }
    for attempt in range(3):
        resp = session.get(COMMONS_API, params=params, timeout=15)
        if resp.status_code == 429:
            wait = 4 * (attempt + 1)
            print(f"  rate-limited (429), sleeping {wait}s...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        break
    else:
        return []

    pages = resp.json().get("query", {}).get("pages", {})
    results: list[dict] = []
    for page in pages.values():
        info_list = page.get("imageinfo") or []
        if not info_list:
            continue
        info = info_list[0]
        if info.get("mime", "") not in ALLOWED_MIMES:
            continue
        thumb_url = info.get("thumburl") or info.get("url")
        if not thumb_url or not thumb_url.startswith("https://"):
            continue
        width = int(info.get("thumbwidth") or info.get("width") or 0)
        height = int(info.get("thumbheight") or info.get("height") or 0)
        if width < 200 or height < 150:
            continue
        raw_title = page.get("title", "").removeprefix("File:")
        clean_title = raw_title.rsplit(".", 1)[0].replace("_", " ").strip()
        results.append(
            {
                "title": clean_title[:90],
                "url": thumb_url,
                "page_url": info.get("descriptionurl", ""),
                "width": width,
                "height": height,
                "source": "Wikimedia Commons",
            }
        )
    return results


def download_image(session: requests.Session, url: str) -> Image.Image | None:
    """Download an image URL into memory and verify it decodes with Pillow."""
    try:
        resp = session.get(url, timeout=15)
        if resp.status_code == 429:
            time.sleep(3)
            return None
        if resp.status_code != 200 or len(resp.content) < 2048:
            return None
        img = Image.open(io.BytesIO(resp.content))
        img.load()
        return img.convert("RGB")
    except Exception:
        return None


def save_index(output_dir: Path, metadata: list[dict], embeddings: list[np.ndarray]) -> None:
    emb_matrix = l2_normalize(np.vstack(embeddings).astype(np.float32))
    np.save(output_dir / "embeddings.npy", emb_matrix)
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def build_index(output_dir: Path, per_category: int, resume: bool = True) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    emb_path = output_dir / "embeddings.npy"
    meta_path = output_dir / "metadata.json"

    metadata: list[dict] = []
    embeddings: list[np.ndarray] = []
    if resume and emb_path.exists() and meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        embeddings = list(np.load(emb_path))
        print(f"Resuming from {len(metadata)} existing indexed images.")

    seen_urls = {item["url"] for item in metadata}
    counts: dict[str, int] = {}
    for item in metadata:
        cat = item.get("category", "")
        counts[cat] = counts.get(cat, 0) + 1

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    encoder = ClipOnnxEncoder()

    for category, queries in CATEGORY_QUERIES.items():
        cat_count = counts.get(category, 0)
        if cat_count >= per_category:
            print(f"[{category}] already has {cat_count} images, skipping.")
            continue

        print(f"[{category}] collecting from {cat_count} to {per_category} images...")
        added = 0
        for q in queries:
            if cat_count >= per_category:
                break
            time.sleep(0.6)
            try:
                candidates = search_commons(session, q, limit=12)
            except Exception as exc:
                print(f"  WARN search failed for {q!r}: {exc}")
                continue

            for item in candidates:
                if cat_count >= per_category:
                    break
                if item["url"] in seen_urls:
                    continue
                img = download_image(session, item["url"])
                if img is None:
                    continue
                try:
                    vec = encoder.encode_image(img)
                except Exception as exc:
                    print(f"  WARN encode failed for {item['title']!r}: {exc}")
                    continue

                seen_urls.add(item["url"])
                item["category"] = category
                item["query_seed"] = q
                item["id"] = len(metadata)
                metadata.append(item)
                embeddings.append(vec)
                cat_count += 1
                added += 1
                time.sleep(0.15)

        if added > 0:
            save_index(output_dir, metadata, embeddings)
        print(f"[{category}] now has {cat_count} images (total: {len(metadata)})")

    if not metadata:
        print("ERROR: No images indexed.", file=sys.stderr)
        sys.exit(1)

    save_index(output_dir, metadata, embeddings)
    print(
        f"Done! Saved {len(metadata)} embeddings to {emb_path} "
        f"({emb_path.stat().st_size / 1024:.1f} KB) and {meta_path} "
        f"({meta_path.stat().st_size / 1024:.1f} KB)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
    )
    parser.add_argument("--per-category", type=int, default=18)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    build_index(args.output_dir, args.per_category, resume=not args.no_resume)


if __name__ == "__main__":
    main()
