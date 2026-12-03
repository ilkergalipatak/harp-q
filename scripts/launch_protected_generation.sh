#!/usr/bin/env bash
# Start at the existing physical bank. The three processes don't read each other's receipts.
set -eCuo pipefail
export OUT
OUT=$(dirname "$(realpath "$0")")
old=$(realpath "$1")
export FITDIR="$2"
export PYTHONPATH="$OUT:$old/control:$old:$PWD/online-lease.5elRAF:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
arm="$3"
case "$arm" in
  split|seekable) sources=();;
  native) sources=("$OUT/native_protected_generation.py");;
  *) exit 2;;
esac
(cd "$old"; sha256sum -c --quiet mistral-protected-jit.sha256)
sha256sum "$OUT"/{launch_protected_generation.sh,run_protected_generation.py,protected_generation.py} "${sources[@]}" > "$OUT/$arm-source.sha256"
systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" -u "$OUT/run_protected_generation.py" "$arm" > "$OUT/$arm.log" 2>&1
sha256sum "$OUT/$arm.json"
