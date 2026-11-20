#!/usr/bin/env bash
# Baselines on evaluation run A (first-10-minutes test set):
#   1) triplet-only: Tc=1.5, margin=1.0, unweighted triplet loss; no velocity, anchor-vicinity
#      MSE, or in-between anchor-area loss. Aligned to real-world coordinates via an affine fit.
#   2) triplet + anchor-vicinity MSE: as 1) plus the MSE loss on all 42 anchors (weight 1.0).
# Usage: ./run_baselines.sh <data_path> [main.py args...]
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <data_path> [main.py args...]" >&2
  exit 1
fi
DATA_PATH="$(cd "$1" && pwd)"
shift

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
EVAL_MODE=test_first10
COMMON_ARGS=(
  --data-path "${DATA_PATH}"
  --eval-mode "${EVAL_MODE}"
  --Tc 1.5
  --triplet-margin 1.0
  --loss-weight-triplet 1.0
  --no-speed-constraint-inst
  --no-inbetween-anchor-area-constraint
)

echo "=== Baseline: triplet-only ==="
run_dir=$("${PYTHON}" main.py "${COMMON_ARGS[@]}" --number-of-anc-pos 0 "$@" \
  | tee /dev/stderr | sed -n 's/^Run directory: //p')
payload="${run_dir}offline_eval_payload.pkl"
"${PYTHON}" fit_affine_transform.py --payload "${payload}"
"${PYTHON}" cc_to_map_overlay.py \
  --payload "${payload}" \
  --positions "cc_pos_${EVAL_MODE}_affine" \
  --data-path "${DATA_PATH}"

echo ""
echo "=== Baseline: triplet + anchor-vicinity MSE ==="
run_dir=$("${PYTHON}" main.py "${COMMON_ARGS[@]}" \
  --number-of-anc-pos 42 \
  --anc-pos-file caez-wifi-hallway-proximity-labels.json \
  --loss-weight-anc-mse 1.0 "$@" \
  | tee /dev/stderr | sed -n 's/^Run directory: //p')
payload="${run_dir}offline_eval_payload.pkl"
"${PYTHON}" offline_evaluation.py --payload "${payload}"
"${PYTHON}" cc_to_map_overlay.py \
  --payload "${payload}" \
  --positions "cc_pos_${EVAL_MODE}" \
  --data-path "${DATA_PATH}"

echo ""
echo "Baselines finished."
