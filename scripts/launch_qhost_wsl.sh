#!/usr/bin/env bash
# Use the previously built SM89 kernel and sealed capture; do not expose other matrices.
set -eu
r=$1;study=$2;packs=$3;crc=$4;kernel=$5;py=$6;pin=$7
src="$study/src";cap="$study/capture";locks="$HOME/.cache/harpq-gpu-locks"
venv=$("$py" -c 'import sys;print(sys.prefix)')
test "$(sha256sum "$cap/result.json" | cut -c1-64)" = "$pin"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=FALSE
binds=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r")
for p in "$src" "$venv" "$r/lib" "$crc" "$kernel" "$study/host.so" "$cap" "$packs/manifest.json"; do
  binds+=(--ro-bind "$p" "$p")
done
for ((i=0;i<32;++i));do
  d=3;case "$i" in 1|24|29|30) d=4;;esac
  for ((s=0;s<d;++s));do
    f="$packs/model.layers.$i.mlp.down_proj.$s";binds+=(--ro-bind "$f" "$f")
  done
done
for j in 0 1;do
  arms=(staged host pinned);if ((j));then arms=(pinned host staged);fi
  for arm in "${arms[@]}";do
    out="$study/$j-$arm";mkdir -p "$out/tmp"
    if [[ -e "$out/result.json" ]];then continue;fi
    TMPDIR="$out/tmp" systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- \
      bwrap "${binds[@]}" --bind "$locks" "$locks" --bind "$out" "$out" --chdir "$src" -- \
      "$py" -u scripts/qhost_down.py "$packs" "$cap" "$crc" "$kernel" "$study/host.so" \
      "$out/result.json" "$pin" "$arm" "$j" >>"$out/log" 2>&1 || { tail -8 "$out/log"; exit 1; }
    sha256sum "$out/result.json"
  done
done
