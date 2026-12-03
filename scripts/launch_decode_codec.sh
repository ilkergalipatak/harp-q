#!/usr/bin/env bash
set -eCuo pipefail
study=$(dirname "$(realpath "$0")")
g23=$(realpath "$1")
prior=$(realpath "$2")
jit=$(realpath "$3")
export FITDIR="$4"
export PYTHONPATH="$study:$g23:$prior:$jit/control:$jit:$PWD/online-lease.5elRAF:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HARPQ_LIVE_IO=single
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
(cd "$g23"; sha256sum -c --quiet mistral-live-extent.sha256)
(cd "$prior"; sha256sum -c --quiet mistral-protected-generation.sha256)
(cd "$jit"; sha256sum -c --quiet mistral-protected-jit.sha256)
# A fresh private bank. No reuse or in-place mutation of any existing weights.
export OUT="$study"
systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" "$study/build_literal_transport.py" "$study/bank" > "$study/builder.json"
pin=$(sha256sum "$study/builder.json" | cut -d' ' -f1)
echo "sealed builder $pin"
for tag in 1-lut 2-literal 3-literal 4-lut; do
    export OUT="$study/$tag"
    mkdir -m 700 "$OUT"
    systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" -u "$study/run_decode_codec.py" "${tag#*-}" "$study" "$pin" "$g23/run_protected_generation.py" > "$OUT/run.log" 2>&1
    (cd "$OUT"; sha256sum codec.json split.json split-trace.json > receipt.sha256)
    echo "finished $tag"
done
