#!/usr/bin/env bash
# WSL/ext4 only; inputs already authenticated on this host. No downloads.
set -euo pipefail
umask 077
phase=$1; r=$2; d=$3; s="$d/src"; py="$r/model-venv/bin/python"
q="$r/qlayer.cxf0UF"; a="$r/anchor-allocate.LRK8uR"
dep="$q/down-cell-dev-v1/static-mc1-v1/external-v1/physical-v1/quarters-v1/deployment32-v1"
fb="$dep/down-fallback-v1"; ex="$a/llama-build/bin"; panel="$q/micro-panels/dev.npy"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LD_LIBRARY_PATH="$ex:$r/lib:/usr/lib/wsl/lib"
cd "$s"
if [[ $phase == prepare-io ]]; then
    test ! -e "$d/control-io"
    g++ -std=c++17 -O2 -DHARPQ_HISTORY_PROFILE -DHARPQ_HISTORY_IO -I"$a/llama/include" -I"$a/llama/ggml/include" \
      "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/llama_prefix_control.cpp" \
      -L"$ex" -Wl,-rpath-link,"$ex" -lllama -lggml -lggml-base -o "$d/control-io"
    exit 0
fi
if [[ $phase == prepare ]]; then
    test ! -e "$d/control"
    mkdir -m700 "$d/private"
    cp --reflink=auto "$r/anchor-admit.FKCAXB/weights/q4/model.gguf" "$d/private/q4.gguf"
    (cd "$d/private"; echo "5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32  q4.gguf" | sha256sum -c -)
    g++ -std=c++17 -O2 -DHARPQ_HISTORY_PROFILE -I"$a/llama/include" -I"$a/llama/ggml/include" \
      scripts/llama_prefix_control.cpp -L"$ex" -Wl,-rpath-link,"$ex" -lllama -lggml -lggml-base -o "$d/control"
    sha256sum "$d/control" "$ex"/lib{llama,ggml,ggml-base,ggml-cpu,ggml-cuda}.so > "$d/toolchain.sha256"
    exit 0
fi
row=$4; g=$5
[[ $row =~ ^(0|32)$ && $g =~ ^(2|4)$ && $phase =~ ^(Q|H|C|T|I)$ ]]
t="$d/r$row-$g$phase"; mkdir -m700 "$t"
test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" = 0
nvidia-smi -i 0 --query-gpu=timestamp,uuid,memory.used --format=csv,noheader,nounits -lms 250 > "$t/board.csv" &
monitor=$!; trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
if [[ $phase == H || $phase == C ]]; then
    opts=(); if [[ $phase == C ]]; then opts+=(--ram-parent-lib "$r/qhost.TyC18z/host.so"); fi
    "$py" -u scripts/run_fallback_history_wsl.py "$t" "$r" "$r/mistral-anchor.XdKuDc/packs" \
      "$q/down-cell-dev-v1/pack" "$r/anchor-native.TVRyO7/shared" "$r/qlang.1JZevn/fit/maps.npz" \
      "$r/qswap.BHjozY/probe/result.json" "$r/qswap.BHjozY/grouped" "$q/rows.sha" "$q/leaf-queue.so" \
      "$r/e6-clock.lqHZpI/libharpq_clock.so" "$r/qcompact.V3blrA/build/native/cuda/libharpq_anchor_fused.so" \
      "$fb/compact-v1/build/native/cuda/libharpq_mc1_band_gemv.so" "$r/first-token-v1/installed" \
      "$fb/run/fit/fallback.f16" "$panel" --arms dev-learned --dev-row "$row" --host-gib "$g" \
      --early-down-rank --down-ring "$dep/down-band-screen-v1/band-queue-v1/mbl-ring.so" "${opts[@]}"
else
    layers=14; if [[ $phase == T ]]; then layers=10; fi
    exe="$d/control"; if [[ $phase == I ]]; then exe="$d/control-io"; fi
    "$py" -c 'import sys; from pathlib import Path; from budget_scope import cold_private
p=Path(sys.argv[1]); print(cold_private(p,[p/"q4.gguf"]))' "$d/private" > "$t/cold-pages"
    # Do not expose the panel, other results, donor, or target 65 inside the scorer.
    "$py" -c 'from pathlib import Path; import sys,numpy as np
from harpq.physical_cohort import PROMPT_DEV
from harpq.integrity import sha256_file
from harpq.stream_transfer import inputs
p=Path(sys.argv[1]); assert sha256_file(p)==PROMPT_DEV
print(*inputs(np.load(p,allow_pickle=False),int(sys.argv[2])))' "$panel" "$row" > "$t/input.ids"
    systemd-run --user --quiet --scope -p "MemoryMax=${g}G" -p MemorySwapMax=0 -- \
      bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --unshare-net \
      --ro-bind "$exe" "$exe" --ro-bind "$d/private/q4.gguf" "$d/private/q4.gguf" \
      --ro-bind "$ex" "$ex" --ro-bind "$r/lib" "$r/lib" --chdir / -- bash -eu -c '
        cg=/sys/fs/cgroup$(sed -n "s/^0:://p" /proc/self/cgroup)
        test "$(cat "$cg/memory.max")" = "$3"; test "$(cat "$cg/memory.swap.max")" = 0
        echo "scope $cg $(cat "$cg/memory.max") $(cat "$cg/memory.swap.max")" >&2
        "$1" "$2" "$4" quality-history64
        echo "peak $(cat "$cg/memory.peak")" >&2; cat "$cg/memory.events" >&2
      ' _ "$exe" "$d/private/q4.gguf" "$((g<<30))" "$layers" < "$t/input.ids" > "$t/scores.f32" 2> "$t/control.log"
    test "$(stat -c %s "$t/scores.f32")" = 8192000
    sha256sum "$t/control.log" "$t/scores.f32"
fi
