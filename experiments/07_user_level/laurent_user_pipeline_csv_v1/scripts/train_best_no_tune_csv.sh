#!/usr/bin/env bash
set -euo pipefail

# Faster/debug version: same pipeline but no hyperparameter search.
DATA_DIR="${1:-data}"
MODEL_DIR="${2:-models_best_csv_no_tune}"

mkdir -p "$MODEL_DIR"

python main.py train \
  --data-dir "$DATA_DIR" \
  --train-file "$DATA_DIR/X_train.csv" \
  --label-file "$DATA_DIR/y_train.csv" \
  --up-to P4 \
  --user-agg \
  --user-weight \
  --calibrate \
  --model-dir "$MODEL_DIR"

python main.py predict \
  --data-dir "$DATA_DIR" \
  --test-file "$DATA_DIR/X_kaggle.csv" \
  --model-dir "$MODEL_DIR" \
  --out "$MODEL_DIR/submission.csv" \
  --proba-out "$MODEL_DIR/probabilities.csv"
