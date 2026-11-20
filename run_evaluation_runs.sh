#!/usr/bin/env bash
# Evaluation runs A (first-10-minutes test set) and B (randomly sub-sampled test set)
# with the training parameters in main.py, followed by offline evaluation and map overlays.
# Usage: ./run_evaluation_runs.sh <data_path> [main.py args...]
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <data_path> [main.py args...]" >&2
  exit 1
fi
DATA_PATH="$(cd "$1" && pwd)"
shift

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"

for eval_mode in test_first10 test_subSamp; do
  echo "=== eval_mode=${eval_mode} ==="
  run_dir=$("${PYTHON}" main.py --data-path "${DATA_PATH}" --eval-mode "${eval_mode}" "$@" \
    | tee /dev/stderr | sed -n 's/^Run directory: //p')
  payload="${run_dir}offline_eval_payload.pkl"
  "${PYTHON}" offline_evaluation.py --payload "${payload}"
  "${PYTHON}" cc_to_map_overlay.py \
    --payload "${payload}" \
    --positions "cc_pos_${eval_mode}" \
    --data-path "${DATA_PATH}"
  echo ""
done

echo "Evaluation runs A and B finished."
