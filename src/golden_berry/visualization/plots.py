"""Plot helpers for training curves, confusion matrices, and model comparisons."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

CLASS_NAMES = ["unripe", "ripe"]


def _ensure_dir(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_training_curves(history: dict, model_name: str, out_path: Path) -> Path:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))

    ax_loss.plot(epochs, history["train_loss"], marker="o", label="train")
    ax_loss.plot(epochs, history["val_loss"], marker="o", label="val")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("loss")
    ax_loss.set_title(f"{model_name} — loss")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    ax_acc.plot(epochs, history["train_acc"], marker="o", label="train")
    ax_acc.plot(epochs, history["val_acc"], marker="o", label="val")
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("accuracy")
    ax_acc.set_title(f"{model_name} — accuracy")
    ax_acc.set_ylim(0.0, 1.02)
    ax_acc.legend()
    ax_acc.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(_ensure_dir(out_path), dpi=150)
    plt.close(fig)
    return out_path


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    model_name: str,
    out_path: Path,
    classes: Iterable[str] = CLASS_NAMES,
) -> Path:
    cm_arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=list(classes),
        yticklabels=list(classes),
        ax=ax,
    )
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{model_name} — confusion matrix")
    fig.tight_layout()
    fig.savefig(_ensure_dir(out_path), dpi=150)
    plt.close(fig)
    return out_path


def plot_model_comparison(summary: dict, out_path: Path) -> Path:
    """Grouped bar chart: accuracy / macro-F1 / unripe recall across models, with seed range bars."""
    models = list(summary.keys())
    metrics = ["accuracy", "macro_f1", "unripe_recall"]
    medians = np.array([[summary[m][k]["median"] for k in metrics] for m in models])
    mins = np.array([[summary[m][k]["min"] for k in metrics] for m in models])
    maxs = np.array([[summary[m][k]["max"] for k in metrics] for m in models])
    err_low = medians - mins
    err_high = maxs - medians

    x = np.arange(len(metrics))
    n_models = len(models)
    width = 0.8 / n_models
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, model in enumerate(models):
        ax.bar(
            x + (i - (n_models - 1) / 2) * width,
            medians[i],
            width,
            yerr=[err_low[i], err_high[i]],
            capsize=4,
            label=model,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0.9, 1.01)
    ax.set_ylabel("score (median across 3 seeds; bars = min–max)")
    ax.set_title("Model comparison — test set")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(_ensure_dir(out_path), dpi=150)
    plt.close(fig)
    return out_path


def plot_inference_latency(summary: dict, out_path: Path) -> Path:
    models = list(summary.keys())
    medians = [summary[m]["inference_ms_mean_median"] for m in models]
    fig, ax = plt.subplots(figsize=(6, 4))
    palette = plt.get_cmap("tab10").colors
    bars = ax.bar(models, medians, color=[palette[i % len(palette)] for i in range(len(models))])
    ax.set_ylabel("inference latency (ms / image, mean)")
    ax.set_title("Inference latency on MPS")
    ax.set_yscale("log")
    ax.grid(axis="y", which="both", alpha=0.3)
    for bar, val in zip(bars, medians):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val,
            f"{val:.2f} ms",
            ha="center",
            va="bottom",
        )
    fig.tight_layout()
    fig.savefig(_ensure_dir(out_path), dpi=150)
    plt.close(fig)
    return out_path


def plot_class_balance(splits: dict[str, dict[str, int]], out_path: Path) -> Path:
    """splits: {split_name: {class_name: count}}."""
    split_names = list(splits.keys())
    classes = CLASS_NAMES
    counts = np.array([[splits[s][c] for c in classes] for s in split_names])

    x = np.arange(len(split_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, cls in enumerate(classes):
        ax.bar(x + (i - 0.5) * width, counts[:, i], width, label=cls)
    ax.set_xticks(x)
    ax.set_xticklabels(split_names)
    ax.set_ylabel("image count")
    ax.set_title("Class balance per split")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, cls in enumerate(classes):
        for j, val in enumerate(counts[:, i]):
            ax.text(j + (i - 0.5) * width, val, str(val), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(_ensure_dir(out_path), dpi=150)
    plt.close(fig)
    return out_path


def load_history(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def load_metrics(path: Path) -> dict:
    return json.loads(Path(path).read_text())
