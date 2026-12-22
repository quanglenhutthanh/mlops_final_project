#!/usr/bin/env bash
# scripts/run_experiments.sh
# --------------------------
# Runs all supplementary experiments (Figures 2 & 3, ablation Table 2).
# Assumes the CTGAN and Transformer checkpoints already exist.
#
# Usage:
#   bash scripts/run_experiments.sh [CONFIG]

set -euo pipefail

CONFIG="${1:-configs/default.yaml}"

echo "[1/3] Ablation study (Table 2) ..."
python -m experiments.ablation --config "$CONFIG"

echo "[2/3] Synthetic ratio experiment (Figure 2) ..."
python -m experiments.synthetic_ratio_experiment --config "$CONFIG"

echo "[3/3] Sequence length experiment (Figure 3) ..."
python -m experiments.sequence_length_experiment --config "$CONFIG"

echo "Done. Results in results/ and results/figures/."
