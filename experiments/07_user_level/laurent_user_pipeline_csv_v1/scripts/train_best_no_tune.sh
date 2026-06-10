#!/usr/bin/env bash
set -euo pipefail
bash "$(dirname "$0")/train_best_no_tune_csv.sh" "$@"
