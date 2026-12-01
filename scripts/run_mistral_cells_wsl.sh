#!/usr/bin/env bash
# Existing assets only. Run once per mode, after sealing the candidate pack.
set -euo pipefail
mode=$1; root=$2; study=$3; panel=$4; model=$5; original=$6; crc=$7; maps=$8; py=$9
case "$mode" in control|cells) ;; *) exit 2 ;; esac
src="$study/src"; out="$study/$mode"; cellroot="$study/pack"
pin=8f26572dcbc19ce460b1bb396b942a9298ef8402ca619f87109ab9e821dc4fa3
test "$(sha256sum "$cellroot/manifest.json" | cut -c1-64)" = "$pin"
mkdir -m 700 "$out" "$out/tmp"
paths=("$src" "$("$py" -c 'import sys; print(sys.prefix)')" "$root/lib" "$panel" "$model" "$original" "$crc" "$maps")
if [[ "$mode" == cells ]]; then paths+=("$cellroot"); fi
args=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$root" --unshare-net)
for path in "${paths[@]}"; do args+=(--ro-bind "$path" "$path"); done
args+=(--bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
export TMPDIR="$out/tmp" PYTHONPATH="$src/src:$src/scripts"
systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- \
  bwrap "${args[@]}" --chdir "$src" -- "$py" -u scripts/score_mistral_cells.py \
  "$mode" "$panel" "$model" "$original" "$crc" "$maps" "$cellroot" "$out" "$pin"
