#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/train_best_csv.sh [DATA_DIR] [MODEL_DIR]
#
# Expected files:
#   DATA_DIR/X_train.csv
#   DATA_DIR/y_train.csv
#   DATA_DIR/X_kaggle.csv

DATA_DIR="${1:-data}"
MODEL_DIR="${2:-models_best_csv}"

TRAIN_FILE="$DATA_DIR/X_train.csv"
LABEL_FILE="$DATA_DIR/y_train.csv"
TEST_FILE="$DATA_DIR/X_kaggle.csv"

mkdir -p "$MODEL_DIR"

echo "[train_best_csv] DATA_DIR=$DATA_DIR"
echo "[train_best_csv] MODEL_DIR=$MODEL_DIR"
echo "[train_best_csv] TRAIN_FILE=$TRAIN_FILE"
echo "[train_best_csv] LABEL_FILE=$LABEL_FILE"
echo "[train_best_csv] TEST_FILE=$TEST_FILE"

python main.py train \
  --data-dir "$DATA_DIR" \
  --train-file "$TRAIN_FILE" \
  --label-file "$LABEL_FILE" \
  --up-to P4 \
  --user-agg \
  --user-weight \
  --calibrate \
  --tune \
  --tune-iters 20 \
  --model-dir "$MODEL_DIR"

python main.py predict \
  --data-dir "$DATA_DIR" \
  --test-file "$TEST_FILE" \
  --model-dir "$MODEL_DIR" \
  --out "$MODEL_DIR/submission.csv" \
  --proba-out "$MODEL_DIR/probabilities.csv"

echo "[train_best_csv] done"
echo "Submission:    $MODEL_DIR/submission.csv"
echo "Probabilities: $MODEL_DIR/probabilities.csv"
echo "OOF:           $MODEL_DIR/oof_predictions.csv"
