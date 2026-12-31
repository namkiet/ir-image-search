"""Create the submission archive 24125013.zip excluding caches and build artifacts."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ZIP = ROOT / "24125013.zip"

INCLUDE_PATHS = [
    "README.md",
    "demo.mp4",
    "pyproject.toml",
    "uv.lock",
    "docs",
    "scripts",
    "src",
    "data",
    "tests",
    "report/main.tex",
    "report/main.pdf",
    "report/content",
    "report/figures",
]

SKIP_NAMES = {"__pycache__", ".DS_Store", "Thumbs.db"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".aux", ".log", ".out", ".toc", ".fls", ".fdb_latexmk", ".synctex.gz"}


def should_include(path: Path) -> bool:
    if any(part in SKIP_NAMES for part in path.parts):
        return False
    if path.suffix.lower() in SKIP_SUFFIXES:
        return False
    return True


def main() -> None:
    if OUTPUT_ZIP.exists():
        OUTPUT_ZIP.unlink()
    count = 0
    with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in INCLUDE_PATHS:
            target = ROOT / rel
            if not target.exists():
                continue
            if target.is_file():
                zf.write(target, target.relative_to(ROOT))
                count += 1
            else:
                for p in sorted(target.rglob("*")):
                    if p.is_file() and should_include(p):
                        zf.write(p, p.relative_to(ROOT))
                        count += 1
    size_mb = OUTPUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"Created {OUTPUT_ZIP.name} with {count} files ({size_mb:.2f} MB).")


if __name__ == "__main__":
    main()
