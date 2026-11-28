#!/bin/bash
#SBATCH --job-name=lgr-experiment
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/lgr-%j.out
#SBATCH --error=logs/lgr-%j.err

set -euo pipefail

DATASET_CONFIG=${DATASET_CONFIG:-configs/experiments/datasets/double_gyre_grid_tiny.json}
MODEL_CONFIG=${MODEL_CONFIG:-configs/experiments/models/array_lgr_default.json}
FIGURE_CONFIG=${FIGURE_CONFIG:-configs/experiments/figures/default_report.json}
ARTIFACT_DIR=${ARTIFACT_DIR:-artifacts/experiments}

mkdir -p "${ARTIFACT_DIR}/datasets" "${ARTIFACT_DIR}/results" "${ARTIFACT_DIR}/figures" logs

DATASET_PATH=$(python scripts/experiments/generate_dataset.py \
  --config "${DATASET_CONFIG}" \
  --output-dir "${ARTIFACT_DIR}/datasets")

RESULT_PATH=$(python scripts/experiments/run_lgr_experiment.py \
  --config "${MODEL_CONFIG}" \
  --dataset "${DATASET_PATH}" \
  --output-dir "${ARTIFACT_DIR}/results")

python scripts/experiments/make_figures.py \
  --config "${FIGURE_CONFIG}" \
  --results "${RESULT_PATH}" \
  --output-dir "${ARTIFACT_DIR}/figures"

python scripts/experiments/make_notebook_inputs.py \
  --results "${RESULT_PATH}" \
  --output-dir "${ARTIFACT_DIR}/notebooks"
