#!/usr/bin/env bash
# Serial AB/BA on the fixed unseen row. Never replace an incomplete case.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src:$PWD/scripts" HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
umask 077
if [[ $# == 9 && ( $1 == inner || $1 == inner-text ) ]]; then
  py=$2; hold=$3; matched=$4; index=$5; seal=$6; dir=$7; gib=$8; lane=$9
  export CUDA_MPS_PIPE_DIRECTORY="$dir/pipe" CUDA_MPS_LOG_DIRECTORY="$dir/logs" CUDA_MPS_PINNED_DEVICE_MEM_LIMIT='0=2560M'
  mkdir -- "$dir/pipe" "$dir/logs"
  nvidia-cuda-mps-control -d
  trap 'echo quit | nvidia-cuda-mps-control' EXIT
  if [[ $1 == inner-text ]]; then
    "$py" -u scripts/mlp_text_check.py generate "$dir" "$matched" --index "$index" --seal "$seal" --host "$gib"
  else
    "$py" -u scripts/mlp_stream_pilot.py worker "$dir" "$hold" "$matched" --index "$index" --seal "$seal" --host "$gib" --lane "$lane"
  fi
  exit
fi
if [[ $# != 6 ]] && [[ $# != 7 || $7 != --text ]]; then
  echo 'usage: mlp_stream_pilot.sh PYTHON HOLDOUT_OR_COMPLETED_NATIVE_STUDY PACKET_STUDY ROW_INDEX SEALED_HEAD NEW_OUTPUT [--text]' >&2; exit 2
fi
py=$1; hold=$2; matched=$3; index=$4; seal=$5; out=$6
mkdir -- "$out"
idle() { test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; }
scoped() {
  systemd-run --user --wait --collect --pipe --expand-environment=no -p "MemoryMax=${gib}G" -p MemorySwapMax=0 \
    --working-directory="$PWD" bash "$PWD/scripts/mlp_stream_pilot.sh" "$1" "$py" "$hold" "$matched" "$index" "$seal" "$dir" "$gib" "$2"
}
if [[ $# == 7 ]]; then
  test "$(sha256sum "$hold/audit.json" | cut -d' ' -f1)" = c659897f20d16a51a5345fe23b2f1ddb57d2c9be65f3ced858b1a5b4bb5ff1a9
  for gib in 2 4; do
    idle; dir="$out/h$gib"; mkdir -- "$dir"; scoped inner-text down
  done
  idle; "$py" -u scripts/mlp_text_check.py ref "$out" "$matched"
  sha256sum "$out/text-proof.json"; exit
fi
for gib in 2 4; do
  lanes=(standard down down standard)
  for i in "${!lanes[@]}"; do
    idle; lane=${lanes[$i]}; dir="$out/h$gib-$i-$lane"; mkdir -- "$dir"
    echo "starting host=$gib lane=$lane trial=$i"
    scoped inner "$lane"
  done
done
idle
"$py" -u scripts/mlp_stream_pilot.py oracle "$out" "$hold" "$matched"
"$py" -u scripts/mlp_stream_pilot.py audit "$out" "$hold" "$matched"
sha256sum "$out/audit.json"
