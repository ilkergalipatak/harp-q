#!/usr/bin/env bash
# Use the previously attested client, same IDs and layer counts. No network.
set -eu
parent=$1; study=$2; previous=$3; swap=$4; assets=$5; py=$6
test -s "$study/1-small-full-sparse/result.json"
exe="$previous/build/llama_qcompact_clock"
expected=53817cf63271aa213d549c0ac96ee091ad667397ec3c67b674a9967c2a9199e7
test "$(sha256sum "$exe" | cut -c1-64)" = "$expected"
mkdir "$study/build"
cp "$exe" "$study/build/llama_qcompact_clock"
"$py" scripts/qcompact_external.py "$parent" "$study" "$swap" "$assets" --cold-private
export HARPQ_PAGE_CUDA_LIB="$previous/build/native/cuda/libharpq_anchor_fused.so"
export HARPQ_RESIDENCY_CUDA_LIB="$HARPQ_PAGE_CUDA_LIB"
"$py" -c 'import os;from harpq import mixtral_wsl as w;g=os.environ["CUDA_VISIBLE_DEVICES"]
with w.gpu_lock(g):
 w.check_idle(g);w.verify_cuda_mask(g)'
make test PYTHON="$py" > "$study/full-python.log" 2>&1
tail -4 "$study/full-python.log"
