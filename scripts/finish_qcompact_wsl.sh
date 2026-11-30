#!/usr/bin/env bash
# Called only after receipt of the last clocked worker. No new downloads.
set -eu
parent=$1
study=$2
swap=$3
assets=$4
py=$5
test -s "$study/1-zero-sparse/result.json"
if [ "${6:-all}" != "test-only" ]; then
g++ -std=c++17 -O2 -Wall -Wextra -Werror scripts/llama_qcompact_clock.cpp \
    -I"$assets/llama/include" -I"$assets/llama/ggml/include" -L"$assets/llama-build/bin" \
    -Wl,-rpath-link,"$assets/llama-build/bin" -Wl,-rpath-link,"$parent/lib" \
    -lllama -lggml -lggml-base -o "$study/build/llama_qcompact_clock"
"$py" scripts/qcompact_external.py "$parent" "$study" "$swap" "$assets"
fi
export HARPQ_PAGE_CUDA_LIB="$study/build/native/cuda/libharpq_anchor_fused.so"
export HARPQ_RESIDENCY_CUDA_LIB="$HARPQ_PAGE_CUDA_LIB"
"$py" -c 'import os;from harpq import mixtral_wsl as w;g=os.environ["CUDA_VISIBLE_DEVICES"]
with w.gpu_lock(g):
 w.check_idle(g);w.verify_cuda_mask(g)'
# Physical test cases acquire this same non-reentrant lock themselves.
make test PYTHON="$py" > "$study/full-python-verified.log" 2>&1
tail -4 "$study/full-python-verified.log"
