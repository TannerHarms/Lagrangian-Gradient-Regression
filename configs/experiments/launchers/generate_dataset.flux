#!/bin/bash
# flux: --job-name=lgr-dataset
# flux: --nodes=1
# flux: --nslots=1
# flux: --cores-per-slot=8
# flux: --time-limit=8h

set -euo pipefail

DATASET_CONFIG=${DATASET_CONFIG:-configs/experiments/datasets/production_hpc/ocean_hycom_gulf_stream_uniform_5000_T100.json}
ARTIFACT_DIR=${ARTIFACT_DIR:-artifacts/production_datasets}

mkdir -p "${ARTIFACT_DIR}" logs

python3 scripts/experiments/generate_dataset.py \
  --config "${DATASET_CONFIG}" \
  --output-dir "${ARTIFACT_DIR}"
