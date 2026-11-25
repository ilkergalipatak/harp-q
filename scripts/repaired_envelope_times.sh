#!/usr/bin/env bash
# Cold, sequential runs. Do not run concurrently with any quality/replay job.
set -euo pipefail
if (( $# != 3 )); then echo 'usage: bash scripts/repaired_envelope_times.sh PRIVATE_ROOT IDS LIBRARY' >&2; exit 2; fi
root=$1; ids=$2; lib=$3; py=${PYTHON:-python3}
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
for host in 2 4; do
  for pair in harp:A q4:A q6:A q6:B q4:B harp:B; do
    arm=${pair%:*}; rep=${pair#*:}
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ -n "$busy" ]]; then echo 'GPU compute client active; timing not started' >&2; exit 1; fi
    systemd-run --user --quiet --wait --pipe --working-directory="$PWD" \
      -p "MemoryMax=${host}G" -p MemorySwapMax=0 -p RuntimeMaxSec=300s \
      /usr/bin/env PYTHONPATH=src:scripts "$py" scripts/run_repaired_envelope.py \
      --root "$root" --ids "$ids" --library "$lib" "$arm" "$host" "$rep"
  done
done
