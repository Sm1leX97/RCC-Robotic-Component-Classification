#!/usr/bin/env bash
# Train and evaluate every cell of the fixed grid: 2 modes x 3 seeds x 5 folds,
# 100 epochs, no model selection. Run from the repository root inside the
# `brep2shape` conda environment (see environment.yml). Resumable per fold.
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS="${SEEDS:-0 1 2}"
MODES="${MODES:-linear_probe full_ft}"

python -m robot.verify_data
for mode in $MODES; do
  for seed in $SEEDS; do
    python -m robot.train --mode "$mode" --seed "$seed" "$@"
    python -m robot.verify_run "runs/$mode/seed$seed"
  done
done
python -m robot.aggregate runs/full_ft runs/linear_probe
