#!/usr/bin/env bash
# Isolated extent qualification; no GPU, internet, time claims or full weights.
set -euo pipefail
set -C
umask 077
if (( $#!=5 )); then echo 'usage: SCREEN_ROOT WSL_ROOT MC1_PACK CRC PYTHON' >&2; exit 2; fi
base=$1; root=$2; pack=$3; crc=$4; py=$5
z="$base/band-queue-v1"; src="$z/src"; files="$base/files-v1"; work="$z/work"
h(){ sha256sum "$1" | cut -c1-64; }
test "$(h "$z/kernel.tgz")" = 61dfd4b52d92759da88b97ff4f89b434c0eb6f7b4aa51901b1badaa6e079687a
test "$(h "$z/worker.tgz")" = "${HARPQ_MBL1_QUEUE_WORKER:?}"
mkdir -m700 "$work" "$work/tmp"
export CUDA_VISIBLE_DEVICES="" TMPDIR="$work/tmp" PYTHONPATH="$src/src:$src/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
args=(--ro-bind / / --dev /dev --proc /proc --tmpfs "$root" --unshare-net)
paths=("$src" "$("$py" -c 'import sys; print(sys.prefix)')" "$root/lib" "$crc" "$z/mbl-ring.so" "$pack/manifest.json" "$base/raw.json")
for i in 0 1; do paths+=("$files/model.layers.$i.mlp.down_proj.mbl1"); done
for p in "${paths[@]}"; do args+=(--ro-bind "$p" "$p"); done
args+=(--ro-bind "$files/raw.json" "$z/storage.json" --bind "$work" "$work")
cd "$src"
systemd-run --user --quiet --scope -p MemoryMax=1G -p MemorySwapMax=0 -- ionice -c3 nice -n 19 \
  bwrap "${args[@]}" --chdir "$src" -- "$py" scripts/check_mc1_band_queue.py worker \
    "$files" "$pack/manifest.json" "$base/raw.json" "$z/storage.json" "$crc" "$z/mbl-ring.so" > "$work/raw.json"
"$py" scripts/check_mc1_band_queue.py audit "$work/raw.json" "$(h "$work/raw.json")" "$base/raw.json" > "$work/report.pending.json"
ln "$work/report.pending.json" "$work/verified.json"
(cd "$work"; sha256sum raw.json verified.json > receipts.sha256; cat receipts.sha256 verified.json)
