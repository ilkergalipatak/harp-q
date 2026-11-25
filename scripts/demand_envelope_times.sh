#!/usr/bin/env bash
# Two reversed pairs per no-swap envelope; never run beside other GPU work.
set -euo pipefail
extra=(); hosts=(2 4)
if [[ ${1:-} == --long ]]; then extra=(--long-opening); shift; fi
if (( $# != 3 && $# != 4 )); then echo 'usage: bash scripts/demand_envelope_times.sh [--long] PRIVATE_ROOT IDS LIBRARY [PORTABLE_CONTROL_LIBRARY]' >&2; exit 2; fi
root=$1; ids=$2; lib=$3; py=${PYTHON:-python3}
order=(eager:A demand:A demand:B eager:B)
if (( $# == 4 )); then order=(eager:A fast:A demand:A demand:B fast:B eager:B); fi
if (( ${#extra[@]} )); then hosts=(2); order=(fast:A demand:A demand:B fast:B); fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
for host in "${hosts[@]}"; do
  for pair in "${order[@]}"; do
    measured=$lib
    if (( $# == 4 )) && [[ ${pair%:*} == eager ]]; then measured=$4; fi
    if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; then
      echo 'GPU compute client active; timing not started' >&2; exit 1
    fi
    systemd-run --user --quiet --wait --pipe --working-directory="$PWD" \
      -p "MemoryMax=${host}G" -p MemorySwapMax=0 -p RuntimeMaxSec=300s \
      /usr/bin/env PYTHONPATH=src:scripts "$py" scripts/run_repaired_envelope.py \
      --root "$root" --ids "$ids" --library "$measured" --opening "${pair%:*}" "${extra[@]}" harp "$host" "${pair#*:}"
  done
done
