#!/usr/bin/env bash
# At the G21 physical bank, with pre-existing local dependencies and offline model files.
set -eCuo pipefail
here=$(dirname "$(realpath "$0")")
prior=$(realpath "$1")
jit=$(realpath "$2")
export FITDIR="$3"
export PYTHONPATH="$here:$prior:$jit/control:$jit:$PWD/online-lease.5elRAF:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
(cd "$prior"; sha256sum -c --quiet mistral-protected-generation.sha256)
(cd "$jit"; sha256sum -c --quiet mistral-protected-jit.sha256)
(cd "$here"; sha256sum launch_live_extents.sh live_extents.py live_direct_bank.py run_protected_generation.py > source.sha256)
# Two independent pairs in opposite order; no fastest-of-N, no replacement after an error.
for tag in 1-single 2-merged 3-merged 4-single; do
    export HARPQ_LIVE_IO="${tag#*-}" OUT="$here/$tag"
    mkdir -m 700 "$OUT"
    systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" -u "$here/run_protected_generation.py" split > "$OUT/run.log" 2>&1
    (cd "$OUT"; sha256sum split.json split-trace.json > receipt.sha256)
    echo "finished $tag"
done
