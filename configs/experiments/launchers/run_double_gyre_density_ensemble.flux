#!/bin/bash
# flux: --job-name=lgr-density-ensemble
# flux: --nodes=1
# flux: --nslots=1
# flux: --cores-per-slot=8
# flux: --time-limit=2h

# Parallel Figure 5 density ensemble.  The Python runner uses one process per
# realization; keep each process single-threaded at the BLAS level so eight
# workers consume the eight cores requested above rather than oversubscribing
# the node.
set -euo pipefail

LAUNCHER_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=${REPO_ROOT:-$(cd -- "${LAUNCHER_DIR}/../../.." && pwd)}
OUTPUT_DIR=${OUTPUT_DIR:-artifacts/paper1/expC_density_ensemble}
REALIZATIONS=${REALIZATIONS:-24}
WORKERS=${WORKERS:-8}
SEED=${SEED:-1000}
BLAS_THREADS=${BLAS_THREADS:-1}

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/paper${PYTHONPATH:+:${PYTHONPATH}}"
export OPENBLAS_NUM_THREADS="${BLAS_THREADS}"
export OMP_NUM_THREADS="${BLAS_THREADS}"
export MKL_NUM_THREADS="${BLAS_THREADS}"
export NUMEXPR_NUM_THREADS="${BLAS_THREADS}"
export MPLBACKEND=Agg
if [[ "${OUTPUT_DIR}" = /* ]]; then
  default_mpl_config="${OUTPUT_DIR}/matplotlib"
else
  default_mpl_config="${REPO_ROOT}/${OUTPUT_DIR}/matplotlib"
fi
export MPLCONFIGDIR="${MPLCONFIGDIR:-${default_mpl_config}}"
mkdir -p "${MPLCONFIGDIR}"

args=(
  --output-dir "${OUTPUT_DIR}"
  --realizations "${REALIZATIONS}"
  --workers "${WORKERS}"
  --seed "${SEED}"
)

# Optional overrides, for example:
#   flux batch --env=COUNTS="20 50 100" --env=MODELS="order_1 order_2" ...
if [[ -n ${COUNTS:-} ]]; then
  read -r -a count_values <<< "${COUNTS}"
  args+=(--counts "${count_values[@]}")
fi
if [[ -n ${MODELS:-} ]]; then
  read -r -a model_values <<< "${MODELS}"
  args+=(--models "${model_values[@]}")
fi
if [[ ${NESTED_SAMPLES:-0} == 1 ]]; then
  args+=(--nested-samples)
fi
if [[ ${NO_RESUME:-0} == 1 ]]; then
  args+=(--no-resume)
fi
if [[ ${REFRESH_REFERENCE:-0} == 1 ]]; then
  args+=(--refresh-reference)
fi

python3 scripts/experiments/run_double_gyre_density_ensemble.py "${args[@]}"
