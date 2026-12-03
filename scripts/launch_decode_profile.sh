#!/usr/bin/env bash
set -eCuo pipefail
export OUT
OUT=$(dirname "$(realpath "$0")")
g23=$(realpath "$1")
prior=$(realpath "$2")
jit=$(realpath "$3")
export FITDIR="$4"
export PYTHONPATH="$g23:$prior:$jit/control:$jit:$PWD/online-lease.5elRAF:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HARPQ_LIVE_IO=single
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
(cd "$g23"; sha256sum -c --quiet mistral-live-extent.sha256)
(cd "$prior"; sha256sum -c --quiet mistral-protected-generation.sha256)
(cd "$jit"; sha256sum -c --quiet mistral-protected-jit.sha256)
systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" -u "$OUT/profile_decode_step.py" "$g23/run_protected_generation.py" > "$OUT/run.log" 2>&1
(cd "$OUT"; sha256sum profile.json split.json split-trace.json launch_decode_profile.sh profile_decode_step.py > receipt.sha256)
