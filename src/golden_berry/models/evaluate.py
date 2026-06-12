"""Test-set evaluation: classification metrics + per-image inference latency."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader

from golden_berry.data.dataset import GoldenBerryDataset
from golden_berry.device import select_device, synchronize
from golden_berry.features.transforms import eval_transform
from golden_berry.models.architectures import build_model


def evaluate(cfg: dict, weights: Path, report_dir: Path) -> dict:
    device = select_device()
    print(f"[eval] device={device}  weights={weights}")

    test_ds = GoldenBerryDataset(cfg["data_root"], "test", eval_transform())
    loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    model = build_model(cfg["model"], pretrained=False).to(device)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval()

    preds, labels, times_ms = [], [], []
    with torch.no_grad():
        # warmup
        for x, _ in loader:
            _ = model(x.to(device))
            synchronize(device)
            break
        for x, y in loader:
            x = x.to(device)
            t0 = time.perf_counter()
            out = model(x)
            synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000)
            preds.append(out.argmax(1).item())
            labels.append(y.item())

    preds_arr = np.array(preds)
    labels_arr = np.array(labels)
    target_names = ["unripe", "ripe"]

    report_dir.mkdir(parents=True, exist_ok=True)
    text_report = classification_report(labels_arr, preds_arr, target_names=target_names, digits=4)
    cm = confusion_matrix(labels_arr, preds_arr)
    print(text_report)
    print("Confusion matrix [rows=true, cols=pred]:")
    print(cm)

    p, r, f, _ = precision_recall_fscore_support(labels_arr, preds_arr, average=None,
                                                  labels=[0, 1])
    metrics = {
        "model": cfg["model"],
        "accuracy": float((preds_arr == labels_arr).mean()),
        "macro_f1": float(f1_score(labels_arr, preds_arr, average="macro")),
        "per_class": {
            target_names[i]: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
            }
            for i in range(2)
        },
        "confusion_matrix": cm.tolist(),
        "inference_ms": {
            "mean": float(np.mean(times_ms)),
            "p50": float(np.percentile(times_ms, 50)),
            "p95": float(np.percentile(times_ms, 95)),
            "p99": float(np.percentile(times_ms, 99)),
        },
        "device": str(device),
        "n_test": len(labels_arr),
    }

    out_json = report_dir / f"{cfg['model']}_metrics.json"
    out_json.write_text(json.dumps(metrics, indent=2))
    print(f"\n[eval] mean inference: {metrics['inference_ms']['mean']:.2f} ms "
          f"(p95={metrics['inference_ms']['p95']:.2f} ms)")
    print(f"[eval] saved {out_json}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    evaluate(cfg, args.weights, args.report_dir)


if __name__ == "__main__":
    main()
