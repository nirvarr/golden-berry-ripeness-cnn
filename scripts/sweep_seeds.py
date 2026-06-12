"""Multi-seed sweep: re-split + retrain + eval each model across N seeds."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import yaml

from golden_berry.data.split import make_splits
from golden_berry.models.evaluate import evaluate
from golden_berry.models.train import train

SEEDS = [42, 7, 13]
CONFIGS = ["configs/mobilenet.yaml", "configs/resnet.yaml", "configs/custom_cnn.yaml"]
DATA_ROOT = Path("data/processed")
OUT_DIR = Path("reports/sweep")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, list[dict]] = {}

    for seed in SEEDS:
        print(f"\n{'=' * 60}\n[sweep] seed={seed}: re-splitting data\n{'=' * 60}")
        make_splits(DATA_ROOT, seed=seed)

        for cfg_path in CONFIGS:
            cfg = yaml.safe_load(Path(cfg_path).read_text())
            cfg["seed"] = seed
            cfg["output_dir"] = f"models/sweep/seed{seed}"
            model_name = cfg["model"]

            print(f"\n[sweep] seed={seed}  model={model_name}: training")
            train(cfg)

            weights = Path(cfg["output_dir"]) / f"{model_name}_best.pt"
            metrics = evaluate(cfg, weights, OUT_DIR / f"seed{seed}")
            results.setdefault(model_name, []).append({
                "seed": seed,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "unripe_recall": metrics["per_class"]["unripe"]["recall"],
                "unripe_precision": metrics["per_class"]["unripe"]["precision"],
                "ripe_recall": metrics["per_class"]["ripe"]["recall"],
                "inference_ms_mean": metrics["inference_ms"]["mean"],
            })

    print("\n" + "=" * 60)
    print("[sweep] SUMMARY")
    print("=" * 60)
    summary = {}
    for model, runs in results.items():
        accs = [r["accuracy"] for r in runs]
        f1s = [r["macro_f1"] for r in runs]
        u_recs = [r["unripe_recall"] for r in runs]
        infs = [r["inference_ms_mean"] for r in runs]
        summary[model] = {
            "runs": runs,
            "accuracy": {"median": statistics.median(accs), "min": min(accs), "max": max(accs)},
            "macro_f1": {"median": statistics.median(f1s), "min": min(f1s), "max": max(f1s)},
            "unripe_recall": {"median": statistics.median(u_recs), "min": min(u_recs), "max": max(u_recs)},
            "inference_ms_mean_median": statistics.median(infs),
        }
        print(f"\n{model}:")
        print(f"  accuracy      median={statistics.median(accs):.4f}  range=[{min(accs):.4f}, {max(accs):.4f}]")
        print(f"  macro_f1      median={statistics.median(f1s):.4f}  range=[{min(f1s):.4f}, {max(f1s):.4f}]")
        print(f"  unripe_recall median={statistics.median(u_recs):.4f}  range=[{min(u_recs):.4f}, {max(u_recs):.4f}]")
        print(f"  inference_ms  median={statistics.median(infs):.2f}")

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[sweep] saved {OUT_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()
