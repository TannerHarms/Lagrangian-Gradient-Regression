#!/bin/bash
# flux: --job-name=lgr-dense-dataset
# flux: --nodes=1
# flux: --nslots=1
# flux: --cores-per-slot=8
# flux: --gpus-per-slot=1
# flux: --time-limit=4h

set -euo pipefail

DATASET_CONFIG=${DATASET_CONFIG:-configs/experiments/datasets/canonical_hpc/double_gyre_grid_dense.json}
ARTIFACT_DIR=${ARTIFACT_DIR:-artifacts/canonical_datasets}

mkdir -p "${ARTIFACT_DIR}" logs

python3 scripts/experiments/generate_dataset.py \
  --config "${DATASET_CONFIG}" \
  --output-dir "${ARTIFACT_DIR}"
