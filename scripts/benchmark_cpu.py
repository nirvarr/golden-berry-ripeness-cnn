"""Re-run inference benchmarks on CPU only, for the report's CPU vs MPS table."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from golden_berry.data.dataset import GoldenBerryDataset
from golden_berry.features.transforms import eval_transform
from golden_berry.models.architectures import build_model

CONFIGS = {
    "mobilenet_v2": ("configs/mobilenet.yaml", "models/mobilenet_v2_best.pt"),
    "resnet50":     ("configs/resnet.yaml",    "models/resnet50_best.pt"),
    "custom_cnn":   ("configs/custom_cnn.yaml","models/custom_cnn_best.pt"),
}
OUT = Path("reports/cpu_inference.json")


def bench(model_name: str, cfg_path: str, weights_path: str) -> dict:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    device = torch.device("cpu")
    test_ds = GoldenBerryDataset(cfg["data_root"], "test", eval_transform())
    loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    model = build_model(cfg["model"], pretrained=False).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    times_ms = []
    with torch.no_grad():
        for x, _ in loader:
            _ = model(x.to(device))
            break  # warmup
        for x, _ in loader:
            x = x.to(device)
            t0 = time.perf_counter()
            _ = model(x)
            times_ms.append((time.perf_counter() - t0) * 1000)

    return {
        "model": cfg["model"],
        "device": "cpu",
        "n_test": len(test_ds),
        "inference_ms": {
            "mean": float(np.mean(times_ms)),
            "p50": float(np.percentile(times_ms, 50)),
            "p95": float(np.percentile(times_ms, 95)),
            "p99": float(np.percentile(times_ms, 99)),
        },
    }


def main() -> None:
    results = {}
    for name, (cfg, w) in CONFIGS.items():
        print(f"[bench-cpu] {name} ...")
        r = bench(name, cfg, w)
        print(f"  mean={r['inference_ms']['mean']:.2f} ms  p95={r['inference_ms']['p95']:.2f} ms")
        results[name] = r
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    print(f"[bench-cpu] saved {OUT}")


if __name__ == "__main__":
    main()