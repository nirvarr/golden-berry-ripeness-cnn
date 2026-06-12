"""Render all report figures from saved histories, metrics, and sweep summary."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from golden_berry.visualization.plots import (
    load_history,
    load_metrics,
    plot_class_balance,
    plot_confusion_matrix,
    plot_inference_latency,
    plot_model_comparison,
    plot_training_curves,
)

MODELS = ["mobilenet_v2", "resnet50", "custom_cnn"]
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"
DATA_ROOT = Path("data/processed")


def _split_class_counts() -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for split in ["train", "val", "test"]:
        manifest = DATA_ROOT / f"{split}.txt"
        c = Counter()
        for line in manifest.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            _, cls = line.split(",")
            c[cls] += 1
        counts[split] = {"unripe": c.get("unripe", 0), "ripe": c.get("ripe", 0)}
    return counts


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    for model in MODELS:
        history = load_history(MODELS_DIR / f"{model}_history.json")
        plot_training_curves(history, model, FIGURES_DIR / f"training_curves_{model}.png")

        metrics = load_metrics(REPORTS_DIR / f"{model}_metrics.json")
        plot_confusion_matrix(
            metrics["confusion_matrix"], model, FIGURES_DIR / f"confusion_matrix_{model}.png"
        )

    summary = json.loads((REPORTS_DIR / "sweep" / "summary.json").read_text())
    plot_model_comparison(summary, FIGURES_DIR / "model_comparison.png")
    plot_inference_latency(summary, FIGURES_DIR / "inference_latency.png")

    plot_class_balance(_split_class_counts(), FIGURES_DIR / "class_balance.png")

    print(f"[figures] wrote {len(list(FIGURES_DIR.glob('*.png')))} files to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
