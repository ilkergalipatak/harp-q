#!/usr/bin/env bash
set -eCuo pipefail
export OUT
OUT=$(dirname "$(realpath "$0")")
base=$(realpath "$1")
export FITDIR="$2" CAPDIR="$3" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$OUT:$base:$PWD/online-lease.5elRAF:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
sha256sum -c --quiet "$base/source.sha256"
sha256sum "$OUT"/{run_protected_seek.py,launch_protected_seek.sh,protected_seek.py} > "$OUT/seek-source.sha256"
systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" -u "$OUT/run_protected_seek.py" "$base" "$4" > "$OUT/seek.log" 2>&1
sha256sum "$OUT/seek.json"
