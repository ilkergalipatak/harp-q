#!/usr/bin/env bash
# Attribute verification on actual model reads; do not mix these with release times.
set -euo pipefail
workers=0
if [[ ${1:-} == --workers ]]; then workers=1; shift; fi
if (( $# != 3 + workers )); then echo 'usage: bash scripts/auth_clock_times.sh [--workers] PRIVATE_ROOT IDS DIAG_OR_SERIAL_LIB [HELPER_LIB]' >&2; exit 2; fi
order=(fast:A demand:A demand:B fast:B)
if (( workers )); then order=(serial:A helper:A helper:B serial:B); fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
for gib in 2 4; do
  for arm in "${order[@]}"; do
    lane=${arm%:*}; lib=$3; args=(--auth-clocks --opening "$lane")
    if (( workers )); then
      args=(--auth-workers "$lane" --opening demand)
      if [[ $lane == helper ]]; then lib=$4; fi
    fi
    if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; then
      echo 'GPU already in use' >&2; exit 1
    fi
    systemd-run --user --quiet --wait --pipe --working-directory="$PWD" \
      -p "MemoryMax=${gib}G" -p MemorySwapMax=0 -p RuntimeMaxSec=300s \
      /usr/bin/env PYTHONPATH=src:scripts "${PYTHON:-python3}" scripts/run_repaired_envelope.py \
      "${args[@]}" --root "$1" --ids "$2" --library "$lib" harp "$gib" "${arm#*:}"
  done
done
