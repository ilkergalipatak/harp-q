#!/usr/bin/env bash
# Two reversed pairs per no-swap envelope; never run beside other GPU work.
set -euo pipefail
if (( $# != 3 )); then echo 'usage: bash scripts/demand_envelope_times.sh PRIVATE_ROOT IDS LIBRARY' >&2; exit 2; fi
root=$1; ids=$2; lib=$3; py=${PYTHON:-python3}
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
for host in 2 4; do
  for pair in eager:A demand:A demand:B eager:B; do
    if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; then
      echo 'GPU compute client active; timing not started' >&2; exit 1
    fi
    systemd-run --user --quiet --wait --pipe --working-directory="$PWD" \
      -p "MemoryMax=${host}G" -p MemorySwapMax=0 -p RuntimeMaxSec=300s \
      /usr/bin/env PYTHONPATH=src:scripts "$py" scripts/run_repaired_envelope.py \
      --root "$root" --ids "$ids" --library "$lib" --opening "${pair%:*}" harp "$host" "${pair#*:}"
  done
done
