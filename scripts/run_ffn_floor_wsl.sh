#!/usr/bin/env bash
# Existing authenticated inputs only; use a new output directory for each worker.
set -euo pipefail
umask 077
phase=$1; r=$2; d=$3; s="$d/src"; py="$r/model-venv/bin/python"
pack="$r/mistral-anchor.XdKuDc/packs"; crc="$r/e6-clock.lqHZpI/libharpq_clock.so"
fit="$d/fit.json"; pin=39a029cc5c55b0e033ffc238ed880dc35aeaa38cc5299984d493fd13d6fbd183
test "$(sha256sum "$fit" | cut -c1-64)" = "$pin"
out="$d/$phase"; mkdir "$out" "$out/tmp"
srcs=("$s" "$r/model-venv" "$r/lib" "$pack" "$crc" "$fit")
case "$phase" in
quality-run|diagnostic-run)
    shared="$r/anchor-native.TVRyO7/shared"
    srcs+=("$d/inputs.i64" "$shared")
    worker=scripts/score_ffn_floor.py
    if [[ $phase == diagnostic-run ]]; then worker=scripts/diagnose_ffn_floor.py; fi
    args=("$worker" "$d/inputs.i64" "$pack" "$shared" "$crc" "$fit" "$out" "$pin");;
physical-run)
    srcs+=("$d/quality-run/result.json" "$d/quality-run/witness.npz")
    args=(scripts/read_ffn_floor.py "$d/quality-run" "$pack" "$crc" "$fit" "$out" "$4");;
native-base-0|native-base-32|native-full-0|native-full-32)
    arm=${phase#native-}; row=${arm##*-}; arm=${arm%-*}
    shared="$r/anchor-native.TVRyO7/shared"; rowindex="$r/qlayer.cxf0UF/rows.sha"
    kernel="$r/qcompact.V3blrA/build/native/cuda/libharpq_anchor_fused.so"
    srcs=("$s" "$r/model-venv" "$r/lib" "$crc" "$pack/manifest.json" "$shared" "$d/inputs.i64" "$kernel" "$rowindex")
    while IFS= read -r f; do srcs+=("$pack/$f"); done < <("$py" -c '
import json,sys
for n in json.load(open(sys.argv[1]))["matrices"]:
 for j in range((1 if sys.argv[2]=="base" else 2) if ".mlp." in n else 4): print(f"{n}.{j}")' "$pack/manifest.json" "$arm")
    args=(scripts/native_ffn_floor.py "$arm" "$row" "$d/inputs.i64" "$pack" "$shared" "$rowindex" "$crc" "$kernel" "$out");;
*) exit 2;;
esac
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out/tmp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUBLAS_WORKSPACE_CONFIG=:4096:8
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --unshare-net)
for p in "${srcs[@]}"; do fs+=(--ro-bind "$p" "$p"); done
fs+=(--bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- \
  bwrap "${fs[@]}" --chdir "$s" -- bash -eu -c '
    "$1" -c "import os,tempfile; assert tempfile.gettempdir()==os.environ[\"TMPDIR\"]; assert not os.path.exists(\"$2\")"
    py=$1; shift 2; exec "$py" -u "$@"
  ' _ "$py" "$r/mistral-external-history-v1/model-free/dev.npy" "${args[@]}"
sha256sum "$out/result.json"
