"""Stratified 70/15/15 train/val/test split → split files in data root."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

CLASSES = ("ripe", "unripe")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def make_splits(src: Path, train: float = 0.70, val: float = 0.15, seed: int = 42) -> None:
    rng = random.Random(seed)
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}

    for cls in CLASSES:
        files = sorted(p for p in (src / cls).iterdir()
                       if p.is_file() and p.suffix.lower() in IMG_EXTS)
        rng.shuffle(files)
        n = len(files)
        n_train = int(n * train)
        n_val = int(n * val)
        for f in files[:n_train]:
            splits["train"].append(f"{cls}/{f.name},{cls}")
        for f in files[n_train:n_train + n_val]:
            splits["val"].append(f"{cls}/{f.name},{cls}")
        for f in files[n_train + n_val:]:
            splits["test"].append(f"{cls}/{f.name},{cls}")

    for name, lines in splits.items():
        rng.shuffle(lines)
        (src / f"{name}.txt").write_text("\n".join(lines) + "\n")
        print(f"[split] {name}: {len(lines)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    make_splits(args.src, seed=args.seed)


if __name__ == "__main__":
    main()
