"""Interactive Tk labeler. Keys: r=ripe  u=unripe  s=skip  b=back  q=quit."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from tkinter import Tk, Label

from PIL import Image, ImageTk

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class Labeler:
    def __init__(self, src: Path, ripe_dir: Path, unripe_dir: Path, skip_dir: Path) -> None:
        self.src = src
        self.dirs = {"ripe": ripe_dir, "unripe": unripe_dir, "skip": skip_dir}
        for d in self.dirs.values():
            d.mkdir(parents=True, exist_ok=True)

        self.images = sorted(p for p in src.rglob("*")
                             if p.is_file() and p.suffix.lower() in IMG_EXTS
                             and not any(str(p).startswith(str(d)) for d in self.dirs.values()))
        self.idx = 0
        self.history: list[tuple[Path, Path]] = []

        self.root = Tk()
        self.root.title("Golden Berry Labeler")
        self.img_label = Label(self.root)
        self.img_label.pack()
        self.status = Label(self.root, text="", font=("Helvetica", 14))
        self.status.pack(pady=8)

        self.root.bind("<KeyPress-r>", lambda _e: self.classify("ripe"))
        self.root.bind("<KeyPress-u>", lambda _e: self.classify("unripe"))
        self.root.bind("<KeyPress-s>", lambda _e: self.classify("skip"))
        self.root.bind("<KeyPress-b>", lambda _e: self.undo())
        self.root.bind("<KeyPress-q>", lambda _e: self.root.quit())

    def show(self) -> None:
        if self.idx >= len(self.images):
            self.status.config(text="Done.")
            self.img_label.config(image="")
            return
        path = self.images[self.idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            self.idx += 1
            self.show()
            return
        img.thumbnail((720, 720))
        self.photo = ImageTk.PhotoImage(img)
        self.img_label.config(image=self.photo)
        self.status.config(
            text=f"[{self.idx + 1}/{len(self.images)}]  {path.name}   "
                 f"r=ripe  u=unripe  s=skip  b=back  q=quit"
        )

    def classify(self, cls: str) -> None:
        if self.idx >= len(self.images):
            return
        src = self.images[self.idx]
        dst = self.dirs[cls] / src.name
        if dst.exists():
            dst = dst.with_stem(f"{dst.stem}_{self.idx}")
        shutil.move(str(src), str(dst))
        self.history.append((dst, src))
        self.idx += 1
        self.show()

    def undo(self) -> None:
        if not self.history:
            return
        dst, src = self.history.pop()
        shutil.move(str(dst), str(src))
        self.idx -= 1
        self.show()

    def run(self) -> None:
        self.show()
        self.root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--skip-dir", type=Path, default=Path("data/interim/skipped"))
    args = parser.parse_args()

    Labeler(args.src, args.out / "ripe", args.out / "unripe", args.skip_dir).run()


if __name__ == "__main__":
    main()
