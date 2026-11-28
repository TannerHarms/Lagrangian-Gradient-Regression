#!/bin/bash
#SBATCH --job-name=lgr-dataset
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/lgr-dataset-%j.out
#SBATCH --error=logs/lgr-dataset-%j.err

set -euo pipefail

DATASET_CONFIG=${DATASET_CONFIG:-configs/experiments/datasets/production_hpc/ocean_hycom_gulf_stream_uniform_5000_T100.json}
ARTIFACT_DIR=${ARTIFACT_DIR:-artifacts/production_datasets}

mkdir -p "${ARTIFACT_DIR}" logs

python3 scripts/experiments/generate_dataset.py \
  --config "${DATASET_CONFIG}" \
  --output-dir "${ARTIFACT_DIR}"
