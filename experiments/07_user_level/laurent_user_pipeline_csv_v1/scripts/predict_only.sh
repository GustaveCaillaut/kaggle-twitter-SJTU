#!/usr/bin/env bash
set -euo pipefail
bash "$(dirname "$0")/predict_only_csv.sh" "$@"
