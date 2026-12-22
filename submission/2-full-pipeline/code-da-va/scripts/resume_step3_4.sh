#!/usr/bin/env bash
# Chạy tiếp bước 3 và 4 của run_full_pipeline.sh (bước 1–2 đã xong ở lượt trước).
set -euo pipefail
CONFIG="${1:-configs/default.yaml}"
echo "[3/5] Stage 2: Training Time-Aware Transformer ..."
python -m experiments.train_transformer --config "$CONFIG"
echo ""
echo "[4/5] Evaluating all methods (Table 1) ..."
python -m experiments.evaluate --config "$CONFIG"
echo "Pipeline complete."
