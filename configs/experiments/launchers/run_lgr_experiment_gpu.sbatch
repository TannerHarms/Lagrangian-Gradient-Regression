#!/bin/bash
#SBATCH --job-name=lgr-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/lgr-gpu-%j.out
#SBATCH --error=logs/lgr-gpu-%j.err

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
