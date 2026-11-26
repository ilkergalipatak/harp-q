#!/usr/bin/env bash
# Isolated, offline, serial paired cases. No dependency or model downloads.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src:$PWD/scripts" HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
umask 077
if [[ $# == 7 && $1 == inner ]]; then
  py=$2; index=$3; seal=$4; dir=$5; gib=$6; lane=$7
  export CUDA_MPS_PIPE_DIRECTORY="$dir/pipe" CUDA_MPS_LOG_DIRECTORY="$dir/logs" CUDA_MPS_PINNED_DEVICE_MEM_LIMIT='0=2560M'
  mkdir -- "$dir/pipe" "$dir/logs"
  nvidia-cuda-mps-control -d
  trap 'echo quit | nvidia-cuda-mps-control' EXIT
  "$py" scripts/check_stream_head.py worker "$dir" --index "$index" --seal "$seal" --host "$gib" --lane "$lane"
  exit
fi
if [[ $# != 4 ]]; then echo 'usage: stream_head_pilot.sh PYTHON ROW_INDEX SEALED_HEAD NEW_OUTPUT' >&2; exit 2; fi
py=$1; index=$(realpath -e -- "$2"); seal=$(realpath -e -- "$3"); out=$(realpath -m -- "$4")
mkdir -- "$out"
for gib in 2 4; do
  for lane in resident stream; do
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    dir="$out/h$gib-$lane"; mkdir -- "$dir"
    systemd-run --user --wait --pipe --collect --expand-environment=no -p "MemoryMax=${gib}G" -p MemorySwapMax=0 \
      --working-directory="$PWD" bash "$PWD/scripts/stream_head_pilot.sh" inner "$py" "$index" "$seal" "$dir" "$gib" "$lane"
  done
done
"$py" scripts/check_stream_head.py audit "$out"
sha256sum "$out/audit.json"
