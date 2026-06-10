#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${1:-data}"
OUT_DIR="${2:-user_transformer_campaign_v1_all}"

export TOKENIZERS_PARALLELISM=false
ulimit -n 8192 || true

python run_user_transformer_campaign_v1.py \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --folds 5 \
  --seed 42 \
  --num-workers 0
