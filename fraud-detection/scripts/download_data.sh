#!/usr/bin/env bash
# Download the IEEE-CIS Fraud Detection training files from Kaggle into data/raw.
# Prerequisites:
#   1. pip install kaggle
#   2. ~/.kaggle/kaggle.json with your API token
#   3. Accept the competition rules once at https://www.kaggle.com/c/ieee-fraud-detection/rules
set -euo pipefail

OUT="${1:-data/raw}"
mkdir -p "$OUT"

if ! command -v kaggle >/dev/null 2>&1; then
  echo "kaggle CLI not found. Run: pip install kaggle" >&2
  exit 1
fi

kaggle competitions download -c ieee-fraud-detection -p "$OUT"
unzip -o "$OUT/ieee-fraud-detection.zip" train_transaction.csv train_identity.csv -d "$OUT"
echo "Done:"
ls -lh "$OUT"/train_*.csv
