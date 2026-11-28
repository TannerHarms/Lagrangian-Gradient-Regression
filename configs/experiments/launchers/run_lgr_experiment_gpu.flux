#!/bin/bash
# flux: --job-name=lgr-gpu
# flux: --nodes=1
# flux: --nslots=1
# flux: --cores-per-slot=8
# flux: --gpus-per-slot=1
# flux: --time-limit=2h

set -euo pipefail

DATASET_PATH=${DATASET_PATH:?Set DATASET_PATH to a canonical dense dataset artifact}
MODEL_CONFIG=${MODEL_CONFIG:-configs/experiments/models/array_lgr_gpu.json}
FIGURE_CONFIG=${FIGURE_CONFIG:-configs/experiments/figures/default_report.json}
ARTIFACT_DIR=${ARTIFACT_DIR:-artifacts/experiments_gpu}

mkdir -p "${ARTIFACT_DIR}/results" "${ARTIFACT_DIR}/figures" "${ARTIFACT_DIR}/notebooks" logs

RESULT_PATH=$(python3 scripts/experiments/run_lgr_experiment.py \
  --config "${MODEL_CONFIG}" \
  --dataset "${DATASET_PATH}" \
  --output-dir "${ARTIFACT_DIR}/results")

python3 scripts/experiments/make_figures.py \
  --config "${FIGURE_CONFIG}" \
  --results "${RESULT_PATH}" \
  --output-dir "${ARTIFACT_DIR}/figures"

python3 scripts/experiments/make_notebook_inputs.py \
  --results "${RESULT_PATH}" \
  --output-dir "${ARTIFACT_DIR}/notebooks"
