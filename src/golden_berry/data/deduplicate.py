"""Remove near-duplicate and unreadable images using perceptual hashing."""
from __future__ import annotations

import argparse
from pathlib import Path

import imagehash
from PIL import Image, UnidentifiedImageError

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def deduplicate(src_dir: Path, threshold: int = 5) -> tuple[int, int]:
    seen: list[tuple[imagehash.ImageHash, Path]] = []
    removed = 0
    for path in sorted(src_dir.rglob("*")):
        if path.is_dir() or path.suffix.lower() not in IMG_EXTS:
            continue
        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                h = imagehash.phash(im)
        except (UnidentifiedImageError, OSError):
            path.unlink(missing_ok=True)
            removed += 1
            continue

        if any((h - hh) <= threshold for hh, _ in seen):
            path.unlink(missing_ok=True)
            removed += 1
        else:
            seen.append((h, path))

    return removed, len(seen)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path("data/raw"))
    parser.add_argument("--threshold", type=int, default=5,
                        help="Hamming distance below which images are considered duplicates")
    args = parser.parse_args()
    removed, kept = deduplicate(args.src, args.threshold)
    print(f"[dedupe] removed={removed} kept={kept}")


if __name__ == "__main__":
    main()
