#!/usr/bin/env bash
set -eCuo pipefail
study=$(dirname "$(realpath "$0")")
phase=$1; codec=$(realpath "$2"); g23=$(realpath "$3"); prior=$(realpath "$4"); jit=$(realpath "$5")
export FITDIR="$6" OUT="$study"
export PYTHONPATH="$study:$codec:$g23:$prior:$jit/control:$jit:$PWD/online-lease.5elRAF:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HARPQ_LIVE_IO=single
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
(cd "$codec"; sha256sum -c --quiet mistral-decode-codec.sha256)
(cd "$g23"; sha256sum -c --quiet mistral-live-extent.sha256)
(cd "$prior"; sha256sum -c --quiet mistral-protected-generation.sha256)
(cd "$jit"; sha256sum -c --quiet mistral-protected-jit.sha256)
scope=(systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py")
case "$phase" in
build)
    "${scope[@]}" "$study/build_priced_wire.py" "$study/bank" "$codec" > "$study/builder.json"
    sha256sum "$study/builder.json"
    ;;
run)
    pin=$7
    (cd "$study"; echo "$pin  builder.json" | sha256sum -c --quiet)
    for tag in 1-lut 2-hybrid 3-hybrid 4-lut; do
        export OUT="$study/$tag"
        mkdir -m 700 "$OUT"
        "${scope[@]}" -u "$study/run_decode_codec.py" "${tag#*-}" "$study" "$pin" "$g23/run_protected_generation.py" > "$OUT/run.log" 2>&1
        (cd "$OUT"; sha256sum codec.json split.json split-trace.json > receipt.sha256)
        echo "finished $tag"
    done
    ;;
*) exit 2;;
esac
