#!/bin/bash
#SBATCH --job-name=lgr-dense-dataset
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/lgr-dense-%j.out
#SBATCH --error=logs/lgr-dense-%j.err

set -euo pipefail

DATASET_CONFIG=${DATASET_CONFIG:-configs/experiments/datasets/canonical_hpc/double_gyre_grid_dense.json}
ARTIFACT_DIR=${ARTIFACT_DIR:-artifacts/canonical_datasets}

mkdir -p "${ARTIFACT_DIR}" logs

python3 scripts/experiments/generate_dataset.py \
  --config "${DATASET_CONFIG}" \
  --output-dir "${ARTIFACT_DIR}"
