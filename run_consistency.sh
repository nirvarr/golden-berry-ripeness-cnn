#!/usr/bin/env bash
# Full retrain-for-consistency pipeline after the preprocessing change.
# Sweep (3 seeds) -> primary seed-42 train/eval (x3) -> CPU benchmark -> figures.
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONPATH=src
export MPLBACKEND=Agg          # headless figure rendering
export TOKENIZERS_PARALLELISM=false

PY="python"
CONFIGS_MODELS=("configs/mobilenet.yaml:mobilenet_v2" \
                "configs/resnet.yaml:resnet50" \
                "configs/custom_cnn.yaml:custom_cnn")

echo "=================================================="
echo "[pipeline] START $(date)"
echo "=================================================="

# 1) Multi-seed sweep (re-splits per seed internally; writes reports/sweep/summary.json)
echo "[pipeline] (1/5) seed sweep"
$PY scripts/sweep_seeds.py

# 2) Restore the canonical seed-42 split for the primary checkpoints
echo "[pipeline] (2/5) re-split @ seed 42 (canonical)"
$PY -m golden_berry.data.split --src data/processed --seed 42

# 3) Primary train + 4) eval for each model
for pair in "${CONFIGS_MODELS[@]}"; do
    cfg="${pair%%:*}"; model="${pair##*:}"
    echo "[pipeline] (3/5) train $model ($cfg)"
    $PY -m golden_berry.models.train --config "$cfg"
    echo "[pipeline] (4/5) eval $model"
    $PY -m golden_berry.models.evaluate --config "$cfg" \
        --weights "models/${model}_best.pt" --report-dir reports
done

# 4b) CPU latency benchmark (uses the fresh primary checkpoints)
echo "[pipeline] CPU benchmark"
$PY scripts/benchmark_cpu.py

# 5) Regenerate every figure from the refreshed artifacts
echo "[pipeline] (5/5) figures"
$PY scripts/generate_figures.py

echo "=================================================="
echo "[pipeline] DONE $(date)"
echo "=================================================="
