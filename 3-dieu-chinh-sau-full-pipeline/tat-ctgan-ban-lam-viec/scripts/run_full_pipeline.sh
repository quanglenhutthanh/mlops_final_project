#!/usr/bin/env bash
# scripts/run_full_pipeline.sh
# ----------------------------
# End-to-end TAT-CTGAN training and evaluation pipeline.
#
# Usage:
#   bash scripts/run_full_pipeline.sh [CONFIG]
#
# Default config: configs/default.yaml

set -euo pipefail

CONFIG="${1:-configs/default.yaml}"

echo "============================================================"
echo " TAT-CTGAN Full Pipeline"
echo " Config: $CONFIG"
echo "============================================================"

# 0. Preprocessing (skip if already done)
if [ ! -f "data/processed/train.parquet" ]; then
  echo ""
  echo "[1/5] Preprocessing data ..."
  python -m data.preprocessing --config "$CONFIG"
else
  echo "[1/5] Processed data found — skipping preprocessing."
fi

# 1. Train CTGAN
echo ""
echo "[2/5] Stage 1: Training CTGAN ..."
python -m experiments.train_ctgan --config "$CONFIG"

# 2. Train Time-Aware Transformer
echo ""
echo "[3/5] Stage 2: Training Time-Aware Transformer ..."
python -m experiments.train_transformer --config "$CONFIG"

# 3. Full evaluation (Table 1)
echo ""
echo "[4/5] Evaluating all methods (Table 1) ..."
python -m experiments.evaluate --config "$CONFIG"

# 4. Ablation study (Table 2)
echo ""
echo "[5/5] Running ablation study (Table 2) ..."
python -m experiments.ablation --config "$CONFIG"

echo ""
echo "============================================================"
echo " Pipeline complete. Results saved to:"
echo "   results/table1.csv"
echo "   results/table2_ablation.csv"
echo "   results/figures/"
echo "============================================================"
