#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/predict_only_csv.sh [DATA_DIR] [MODEL_DIR]
DATA_DIR="${1:-data}"
MODEL_DIR="${2:-models_best_csv}"

python main.py predict \
  --data-dir "$DATA_DIR" \
  --test-file "$DATA_DIR/X_kaggle.csv" \
  --model-dir "$MODEL_DIR" \
  --out "$MODEL_DIR/submission.csv" \
  --proba-out "$MODEL_DIR/probabilities.csv"
