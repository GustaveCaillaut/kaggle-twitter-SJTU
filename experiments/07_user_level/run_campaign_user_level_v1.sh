#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${1:-data}"
OUT_DIR="${2:-campaign_user_level_v1}"

python campaign_user_level_v1.py \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR"

printf '\nDone. Results in %s\n' "$OUT_DIR"
