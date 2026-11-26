#!/usr/bin/env bash
# Usage: bash scripts/mixtral_vo_run.sh ROOT PACKAGE SHARD IDS TEST_PROMPTS TRACE_LIB FAST_LIB
set -euo pipefail
[[ $# == 7 ]]
root=$1; package=$2; shard=$3; old=$4; prompts=$5; trace=$6; fast=$7
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=${PYTHON:-python3}
umask 077
mkdir "$root/workers"
idle() {
  [[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == 'NVIDIA GeForce RTX 4090' ]]
  [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
}
worker() {
  local mode=$1 p=$2 name=$3 lib=$4
  shift 4
  idle
  echo "starting $name"
  "$py" scripts/mixtral_vo_worker.py "$mode" "$p" --out "$root/workers/$name" \
    --package "$package" --library "$lib" --inputs "$root/inputs" --old "$old" --prompts "$prompts" \
    "$@" 2>"$root/workers/$name.stderr"
  echo "completed $name"
}
worker bf16 0 bf16 "$trace" --shard "$shard"
for p in 2 3 4; do
  worker dense "$p" "dense$p" "$trace"
  worker trace "$p" "trace$p" "$trace"
done
for trial in 0 1 2; do
  for slot in 0 1 2; do
    p=$((2+(trial+slot)%3))
    worker clock "$p" "clock$trial-$p" "$fast"
  done
done
