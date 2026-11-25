#!/usr/bin/env bash
# Three serial cold Mistral workers; no downloads or model-file writes.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src:$PWD/scripts" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
umask 077
if [[ ( $# == 5 || $# == 6 ) && $1 == inner ]]; then
  lane=$2; index=$3; out=$4; py=$5
  export CUDA_MPS_PIPE_DIRECTORY="$out/pipe" CUDA_MPS_LOG_DIRECTORY="$out/logs" CUDA_MPS_PINNED_DEVICE_MEM_LIMIT='0=2560M'
  mkdir -- "$out/pipe" "$out/logs"
  nvidia-cuda-mps-control -d
  trap 'echo quit | nvidia-cuda-mps-control' EXIT
  if [[ $lane == spread && $# == 6 ]]; then
    "$py" scripts/check_layer_spread.py worker "$out" --index "$index" --host "$6"
    exit
  fi
  args=()
  if (( $# == 6 )); then args+=(--joint-host-gib "$6"); fi
  "$py" scripts/embedding_row_pilot.py "$lane" "$index" "$out" "${args[@]}"
  exit
fi
if [[ $# != 2 && !( $# == 3 && ( $3 == --joint || $3 == --spread ) ) ]]; then echo 'usage: embedding_row_pilot.sh SEALED_INDEX NEW_ABSOLUTE_OUTPUT [--joint|--spread]' >&2; exit 2; fi
index=$(realpath -e -- "$1");out=$(realpath -m -- "$2");py=$(command -v "${PYTHON:-python3}")
mkdir -- "$out"
run_lane() {
  local lane=$1 dest=$2 gib=$3
  shift 3
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
  mkdir -- "$out/$dest"
  systemd-run --user --wait --collect --pipe -p "MemoryMax=${gib}G" -p MemorySwapMax=0 --working-directory="$PWD" \
    bash "$PWD/scripts/embedding_row_pilot.sh" inner "$lane" "$index" "$out/$dest" "$py" "$@"
}
if (( $# == 3 )); then
  if [[ $3 == --spread ]]; then
    for gib in 2 4; do run_lane spread "h$gib" "$gib" "$gib"; done
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    "$py" scripts/check_layer_spread.py replay "$out"
    sha256sum "$out/audit.json"
    exit
  fi
  for gib in 2 4; do
    for lane in resident reinvest; do run_lane "$lane" "h${gib}-$lane" "$gib" "$gib"; done
  done
  "$py" scripts/joint_row_audit.py "$out"
  exit
fi
for lane in resident rows reinvest; do run_lane "$lane" "$lane" 2; done
"$py" scripts/embedding_row_pilot.py audit "$index" "$out"
sha256sum "$out/audit.json"
