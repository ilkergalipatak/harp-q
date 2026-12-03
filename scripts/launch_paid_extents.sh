#!/usr/bin/env bash
# Physical bank environment; CPU/file replay only, excluding CUDA and model timings.
set -eCuo pipefail
here=$(dirname "$(realpath "$0")")
export PYTHONPATH="$here:$here/..:$PWD/online-lease.5elRAF:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
worker=("$py" "$here/replay_paid_extents.py" "$1" "$here/../cost-quote.json")
systemd-run --user --scope --quiet -p MemoryMax=1G -p MemorySwapMax=0 -- "${worker[@]}" > "$here/replay.json"
sha256sum "$here/replay.json"
cat "$here/replay.json"
