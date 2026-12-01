#!/usr/bin/env bash
# Isolated CPU reader: width-one answer digests are available only to the auditor.
set -euo pipefail
set -C
umask 077
if (( $#!=5 )); then echo 'usage: SCREEN_ROOT WSL_ROOT MC1_PACK CRC PYTHON' >&2; exit 2; fi
base=$1; root=$2; pack=$3; crc=$4; py=$5
z="$base/prefill-union-v1"; q="$base/band-queue-v1"; files="$base/files-v1"; src="$z/src"; out="$z/work"
h(){ sha256sum "$1" | cut -c1-64; }
test "$(h "$z/worker.tgz")" = "${HARPQ_UNION_SHA:?}"
test "$(h "$q/kernel.tgz")" = 61dfd4b52d92759da88b97ff4f89b434c0eb6f7b4aa51901b1badaa6e079687a
test "$(h "$q/worker.tgz")" = 36886a47cbf4fa7c1248ee2d9d084b9fd6f35f59a967c795931896dcc58d6b08
mkdir -m700 "$out" "$out/tmp"
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$src/src:$src/scripts" TMPDIR="$out/tmp"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$src"
"$py" scripts/audit_mc1_prefill_union.py --help >/dev/null
"$py" -m unittest discover -s tests -p test_mc1_prefill_union.py
args=(--ro-bind / / --dev /dev --proc /proc --tmpfs "$root" --unshare-net)
paths=("$src" "$("$py" -c 'import sys; print(sys.prefix)')" "$root/lib" "$crc" "$q/mbl-ring.so" "$pack/manifest.json" "$base/raw.json")
for i in 0 1; do paths+=("$files/model.layers.$i.mlp.down_proj.mbl1"); done
for p in "${paths[@]}"; do args+=(--ro-bind "$p" "$p"); done
args+=(--ro-bind "$files/raw.json" "$z/storage.json" --bind "$out" "$out")
systemd-run --user --quiet --scope -p MemoryMax=1G -p MemorySwapMax=0 -- ionice -c3 nice -n 19 \
  bwrap "${args[@]}" --chdir "$src" -- "$py" scripts/audit_mc1_prefill_union.py worker \
    "$files" "$pack/manifest.json" "$base/raw.json" "$z/storage.json" "$crc" "$q/mbl-ring.so" > "$out/raw.json"
"$py" scripts/audit_mc1_prefill_union.py audit "$out/raw.json" "$(h "$out/raw.json")" \
  "$base/raw.json" "$q/work/raw.json" > "$out/report.pending.json"
ln "$out/report.pending.json" "$out/verified.json"
(cd "$out"; sha256sum raw.json verified.json > receipts.sha256; cat receipts.sha256 verified.json)
