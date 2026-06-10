#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${1:-data}"
OUT_DIR="${2:-user_transformer_campaign_v1}"

# Sécurité HF : à activer si les modèles sont déjà dans le cache et qu'on veut éviter les appels hub.
# export HF_HUB_OFFLINE=1
# export TRANSFORMERS_OFFLINE=1

export TOKENIZERS_PARALLELISM=false
ulimit -n 8192 || true

python run_user_transformer_campaign_v1.py \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --folds 5 \
  --seed 42 \
  --num-workers 0 \
  --only-run CAM_USER_Y11BAL_l256 TXLMR_USER_Y26_l256
