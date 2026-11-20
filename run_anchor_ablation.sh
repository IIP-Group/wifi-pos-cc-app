#!/usr/bin/env bash
# Ablation over the number of anchor locations (42/30/20/15/10/5) for both evaluation runs.
# Training runs for 50 epochs (overrides the 100 in main.py); all other parameters as in main.py.
# Metrics are evaluated on all 42 anchor locations.
# Usage: ./run_anchor_ablation.sh <data_path> [main.py args...]
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <data_path> [main.py args...]" >&2
  exit 1
fi
DATA_PATH="$(cd "$1" && pwd)"
shift

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
EPOCHS="${EPOCHS:-50}"
ANCHOR_COUNTS=(42 30 20 15 10 5)
EVAL_MODES=(test_first10 test_subSamp)

for n_anc in "${ANCHOR_COUNTS[@]}"; do
  if [[ "${n_anc}" == 42 ]]; then
    anc_json="caez-wifi-hallway-proximity-labels.json"
  else
    anc_json="caez-wifi-hallway-proximity-labels-${n_anc}anc.json"
  fi

  for eval_mode in "${EVAL_MODES[@]}"; do
    echo "=== n_anc=${n_anc}  eval_mode=${eval_mode}  epochs=${EPOCHS}  anc-pos-file=${anc_json} ==="
    run_dir=$("${PYTHON}" main.py \
      --data-path "${DATA_PATH}" \
      --epochs "${EPOCHS}" \
      --eval-mode "${eval_mode}" \
      --anc-pos-file "${anc_json}" "$@" \
      | tee /dev/stderr | sed -n 's/^Run directory: //p')
    "${PYTHON}" offline_evaluation.py --payload "${run_dir}offline_eval_payload.pkl"
    echo ""
  done
done

echo "Anchor ablation finished."
