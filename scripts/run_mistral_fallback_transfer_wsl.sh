#!/usr/bin/env bash
# Four numerical forwards; no decoder benchmark or publication panel is mounted.
set -euo pipefail
umask 077
(( $# == 12 )) || { echo 'usage: ROOT STUDY PY DEV_DIR FIT_SEAL SHARED ORIGINAL MC1 MAP CRC FIT_GATE TABLE' >&2; exit 2; }
r=$1; study=$2; py=$3; dev=$4; fit=$5; shared=$6; original=$7; mc1=$8; maps=$9
shift 9; crc=$1; gate=$2; table=$3
src="$study/src"; cd "$src"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8 PYTHONPATH="$src/src:$src/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
mkdir -m700 "$study/runs"
make test PYTHON="$py" > "$study/cpu.log" 2>&1
tail -4 "$study/cpu.log"
for mode in ordinary learned; do
  for half in 0 1; do
    dest="$study/runs/$mode-$half"; mkdir -m700 "$dest" "$dest/tmp"
    args=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --unshare-net)
    for f in "$src" "$("$py" -c 'import sys; print(sys.prefix)')" "$r/lib" "$dev/dev.npy" "$dev/seal.json" "$fit" "$shared" "$original" "$mc1" "$maps" "$crc" "$gate"; do
      args+=(--ro-bind "$f" "$f")
    done
    if [[ "$mode" == learned ]]; then args+=(--ro-bind "$table" "$table"); fi
    args+=(--bind "$dest" "$dest" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks" --chdir "$src")
    export TMPDIR="$dest/tmp"
    echo "starting $mode half $half"
    systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- bwrap "${args[@]}" -- "$py" -u \
      scripts/score_fallback_transfer.py "$mode" "$half" "$dev/dev.npy" "$dev/seal.json" "$fit" "$shared" "$original" \
      "$mc1" "$maps" "$crc" "$gate" "$table" "$dest" > "$dest/worker.log" 2>&1
    sha256sum "$dest/result.json"
  done
done
