#!/usr/bin/env bash
# Call from the physical split-bank directory with its original environment.
set -eCuo pipefail
export OUT
OUT=$(dirname "$(realpath "$0")")
export FITDIR="$1" CAPDIR="$2"
export PYTHONPATH="$OUT:$PWD/online-lease.5elRAF:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
sha256sum "$OUT"/{run_protected_jit.py,launch_protected_jit.sh,protected_rate.py,protected_jit.py} > "$OUT/source.sha256"
phase() {
    sha256sum -c --quiet "$OUT/source.sha256"
    systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" -u "$OUT/run_protected_jit.py" "$@"
}
phase serve > "$OUT/serve.log" 2>&1
pin=$(sha256sum "$OUT/serve.json" | cut -d' ' -f1)
phase oracle "$pin" > "$OUT/oracle.log" 2>&1
sha256sum "$OUT/serve.json" "$OUT/oracle.json"
