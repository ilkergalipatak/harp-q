#!/usr/bin/env bash
# Invoke from the new study leaf in the existing first-use WSL environment.
set -eCuo pipefail
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$1" in
    policy) sha256sum MISTRAL_MIDDLE_PURCHASE.md middle_purchase.py screen_middle_purchase.py launch_middle_purchase.sh > source.sha256 ;;
    error) test "${#POLICY_PIN}" -eq 64 ;;
    *) exit 2 ;;
esac
sha256sum -c --quiet source.sha256
systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" -u screen_middle_purchase.py "$1" > "$1.log" 2>&1
sha256sum "$1.json"
