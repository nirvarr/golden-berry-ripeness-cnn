"""Render the research pipeline diagram for Chapter 3."""
from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

OUT = Path("golden-berry-research-project-template-latex/figures/research_flow.png")


def main() -> None:
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4)
    ax.axis("off")

    stages = [
        ("Image\nAcquisition\n(web scrape)", "#E8F0FE"),
        ("Perceptual-hash\nDeduplication", "#E8F0FE"),
        ("Manual\nLabelling\n(GUI)", "#E8F0FE"),
        ("Stratified Split\n70 / 15 / 15", "#FFF4E5"),
        ("Train\n3 architectures\n(3 seeds)", "#E6F4EA"),
        ("Evaluation\n(metrics +\nlatency)", "#FCE8E6"),
    ]

    box_w, box_h, gap = 1.95, 1.7, 0.25
    x = 0.2
    centers = []
    for label, colour in stages:
        rect = mpatches.FancyBboxPatch(
            (x, 1.1), box_w, box_h,
            boxstyle="round,pad=0.04,rounding_size=0.18",
            linewidth=1.1, edgecolor="#3C4043", facecolor=colour,
        )
        ax.add_patch(rect)
        ax.text(x + box_w / 2, 1.1 + box_h / 2, label,
                ha="center", va="center", fontsize=10)
        centers.append(x + box_w / 2)
        x += box_w + gap

    for i in range(len(centers) - 1):
        ax.annotate(
            "",
            xy=(centers[i + 1] - box_w / 2 - 0.02, 1.1 + box_h / 2),
            xytext=(centers[i] + box_w / 2 + 0.02, 1.1 + box_h / 2),
            arrowprops=dict(arrowstyle="->", lw=1.2, color="#3C4043"),
        )

    ax.text(7, 3.55, "RO1 — Dataset", fontsize=10, ha="center", style="italic", color="#1A73E8")
    ax.text(11.4, 3.55, "RO2", fontsize=10, ha="center", style="italic", color="#188038")
    ax.text(13.3, 3.55, "RO3", fontsize=10, ha="center", style="italic", color="#C5221F")

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[pipeline] wrote {OUT}")


if __name__ == "__main__":
    main()
