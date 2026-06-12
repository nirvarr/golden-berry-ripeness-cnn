"""PyTorch Dataset reading from {split}.txt manifest files."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from PIL import Image
from torch.utils.data import Dataset

CLASS_TO_IDX: dict[str, int] = {"unripe": 0, "ripe": 1}
IDX_TO_CLASS: dict[int, str] = {v: k for k, v in CLASS_TO_IDX.items()}


class GoldenBerryDataset(Dataset):
    def __init__(self, root: str | Path, split: str, transform: Callable | None = None) -> None:
        self.root = Path(root)
        self.transform = transform
        manifest = self.root / f"{split}.txt"
        if not manifest.exists():
            raise FileNotFoundError(f"Missing split manifest: {manifest}")
        self.samples: list[tuple[Path, int]] = []
        for line in manifest.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            rel, cls = line.split(",")
            self.samples.append((self.root / rel, CLASS_TO_IDX[cls]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label
