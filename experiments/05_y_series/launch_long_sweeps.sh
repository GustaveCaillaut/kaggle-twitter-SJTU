#!/usr/bin/env bash
set -euo pipefail

# Lance successivement :
#   1. CamemBERT-large tuned
#   2. Gros sweep staged/LR Twitter-XLM-R + CamemBERT-base
#
# À lancer idéalement dans tmux/screen :
#   tmux new -s kaggle_sweep
#   bash launch_long_sweeps.sh
#
# Le script est relançable : les scripts Python sautent les runs déjà DONE
# si --skip-done garde sa valeur par défaut.

export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

DATA_DIR="${DATA_DIR:-data}"
NUM_WORKERS="${NUM_WORKERS:-2}"

OUT_CAML="${OUT_CAML:-outputs_camembert_large_tuned}"
OUT_STAGE="${OUT_STAGE:-outputs_staged_transformer_full_sweep}"

LOG_DIR="${LOG_DIR:-logs_long_sweeps}"
mkdir -p "$LOG_DIR"

echo "============================================================"
echo "[preflight] $(date '+%Y-%m-%d %H:%M:%S')"
echo "DATA_DIR=$DATA_DIR"
echo "OUT_CAML=$OUT_CAML"
echo "OUT_STAGE=$OUT_STAGE"
echo "NUM_WORKERS=$NUM_WORKERS"
echo "============================================================"

required_files=(
  "run_camembert_large_tuned_experiments.py"
  "run_staged_transformer_full_sweep.py"
  "run_y_experiments.py"
  "run_base_2.py"
  "$DATA_DIR/X_train.csv"
  "$DATA_DIR/y_train.csv"
  "$DATA_DIR/X_kaggle.csv"
)

for f in "${required_files[@]}"; do
  if [[ ! -e "$f" ]]; then
    echo "[ERROR] Missing required file: $f" >&2
    exit 1
  fi
done

echo "[models check] This assumes these models are already cached locally:"
echo "  - almanach/camembert-large"
echo "  - camembert-base"
echo "  - cardiffnlp/twitter-xlm-roberta-base"
echo

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
fi

echo
echo "============================================================"
echo "[1/2] CamemBERT-large tuned starts at $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

python run_camembert_large_tuned_experiments.py \
  --data-dir "$DATA_DIR" \
  --output-dir "$OUT_CAML" \
  --num-workers "$NUM_WORKERS" \
  --train-mode split \
  --local-files-only \
  --continue-on-error \
  --grad-accum-steps 2 \
  2>&1 | tee "$LOG_DIR/camembert_large_tuned_$(date '+%Y%m%d_%H%M%S').log"

echo
echo "============================================================"
echo "[2/2] Staged full sweep starts at $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

python run_staged_transformer_full_sweep.py \
  --data-dir "$DATA_DIR" \
  --output-dir "$OUT_STAGE" \
  --num-workers "$NUM_WORKERS" \
  --train-mode split \
  --local-files-only \
  --continue-on-error \
  2>&1 | tee "$LOG_DIR/staged_full_sweep_$(date '+%Y%m%d_%H%M%S').log"

echo
echo "============================================================"
echo "[done] All sweeps finished at $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
echo "Results:"
echo "  $OUT_CAML/global_results.csv"
echo "  $OUT_STAGE/global_results.csv"
