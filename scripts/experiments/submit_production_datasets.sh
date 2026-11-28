#!/bin/bash

set -euo pipefail

ARTIFACT_DIR=${ARTIFACT_DIR:-artifacts/production_datasets}
GPU_WALLTIME=${GPU_WALLTIME:-${WALLTIME:-240}}
CPU_WALLTIME=${CPU_WALLTIME:-${WALLTIME:-480}}
SLURM_GPU_OPTION=${SLURM_GPU_OPTION:-}

PRODUCTION_DATASET_CONFIGS=(
  configs/experiments/datasets/production_hpc/double_gyre_uniform_5000_T100.json
  configs/experiments/datasets/production_hpc/bickley_jet_uniform_5000_T100.json
  configs/experiments/datasets/production_hpc/abc_flow_uniform_15000_T100.json
  configs/experiments/datasets/production_hpc/ocean_hycom_gulf_stream_uniform_5000_T100.json
)

usage() {
  printf 'Usage: %s flux|slurm|local [config ...]\n' "$0"
  printf '\nEnvironment overrides:\n'
  printf '  ARTIFACT_DIR   output directory, default artifacts/production_datasets\n'
  printf '  WALLTIME       walltime for all submitted jobs\n'
  printf '  GPU_WALLTIME   walltime for analytic GPU jobs, default 240 minutes\n'
  printf '  CPU_WALLTIME   walltime for ocean/gridded CPU jobs, default 480 minutes\n'
  printf '  SLURM_GPU_OPTION optional Slurm GPU request, e.g. --gres=gpu:1\n'
  printf '\nWalltime examples:\n'
  printf '  360        360 minutes, accepted by Flux and Slurm\n'
  printf '  6h         accepted directly by Flux, converted to 06:00:00 for Slurm\n'
  printf '  06:00:00   accepted directly by Slurm, converted to seconds for Flux\n'
}

launcher_kind_for_config() {
  local config=$1
  if [[ "$config" == *ocean* || "$config" == *hycom* || "$config" == *oscar* ]]; then
    printf 'cpu\n'
  else
    printf 'gpu\n'
  fi
}

normalize_walltime() {
  local scheduler=$1
  local raw=$2
  python3 - "$scheduler" "$raw" <<'PY'
import re
import sys

scheduler, raw = sys.argv[1], sys.argv[2].strip()

def die(message: str) -> None:
    raise SystemExit(f"invalid walltime {raw!r}: {message}")

def from_hms(value: str) -> int:
    parts = [int(part) for part in value.split(":")]
    if len(parts) == 2:
        hours, minutes, seconds = 0, parts[0], parts[1]
    elif len(parts) == 3:
        hours, minutes, seconds = parts
    else:
        die("expected MM:SS or HH:MM:SS")
    if minutes >= 60 or seconds >= 60:
        die("minutes and seconds must be less than 60")
    return hours * 3600 + minutes * 60 + seconds

def to_seconds(value: str) -> int:
    if re.fullmatch(r"\d+", value):
        return int(value) * 60
    if re.fullmatch(r"\d+:\d{1,2}(:\d{1,2})?", value):
        return from_hms(value)
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([smhd])", value, re.IGNORECASE)
    if match:
        amount = float(match.group(1))
        unit = match.group(2).lower()
        scale = {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]
        return int(round(amount * scale))
    die("use minutes, HH:MM:SS, or a duration such as 6h")

seconds = to_seconds(raw)
if seconds <= 0:
    die("must be positive")

if scheduler == "flux":
    print(f"{seconds}s")
elif scheduler == "slurm":
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, seconds = divmod(rem, 60)
    if days:
        print(f"{days}-{hours:02d}:{minutes:02d}:{seconds:02d}")
    else:
        print(f"{hours:02d}:{minutes:02d}:{seconds:02d}")
else:
    raise SystemExit(f"unknown scheduler: {scheduler}")
PY
}

run_local() {
  local config=$1
  python3 scripts/experiments/generate_dataset.py \
    --config "$config" \
    --output-dir "$ARTIFACT_DIR"
}

submit_flux() {
  local config=$1
  local kind
  kind=$(launcher_kind_for_config "$config")
  local launcher=configs/experiments/launchers/generate_dataset.flux
  local raw_walltime=$CPU_WALLTIME
  if [[ "$kind" == "gpu" ]]; then
    launcher=configs/experiments/launchers/generate_dense_dataset_gpu.flux
    raw_walltime=$GPU_WALLTIME
  fi
  local walltime
  walltime=$(normalize_walltime flux "$raw_walltime")
  flux batch \
    --time-limit="$walltime" \
    --env=DATASET_CONFIG="$config" \
    --env=ARTIFACT_DIR="$ARTIFACT_DIR" \
    "$launcher"
}

submit_slurm() {
  local config=$1
  local kind
  kind=$(launcher_kind_for_config "$config")
  local launcher=configs/experiments/launchers/generate_dataset.sbatch
  local raw_walltime=$CPU_WALLTIME
  if [[ "$kind" == "gpu" ]]; then
    raw_walltime=$GPU_WALLTIME
  fi
  local walltime
  walltime=$(normalize_walltime slurm "$raw_walltime")
  local args=(
    --time="$walltime"
    --export=ALL,DATASET_CONFIG="$config",ARTIFACT_DIR="$ARTIFACT_DIR"
  )
  if [[ -n "$SLURM_GPU_OPTION" && "$kind" == "gpu" ]]; then
    args+=("$SLURM_GPU_OPTION")
  fi
  sbatch "${args[@]}" "$launcher"
}

main() {
  if [[ $# -lt 1 ]]; then
    usage >&2
    exit 2
  fi

  local target=$1
  shift
  local configs=("$@")
  if [[ ${#configs[@]} -eq 0 ]]; then
    configs=("${PRODUCTION_DATASET_CONFIGS[@]}")
  fi

  mkdir -p "$ARTIFACT_DIR" logs
  local config
  for config in "${configs[@]}"; do
    case "$target" in
      flux)
        submit_flux "$config"
        ;;
      slurm)
        submit_slurm "$config"
        ;;
      local)
        run_local "$config"
        ;;
      *)
        usage >&2
        exit 2
        ;;
    esac
  done
}

main "$@"
