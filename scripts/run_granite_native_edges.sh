#!/usr/bin/env bash
# The private WSL project tree must be underneath the hidden mount, not /pack.
set -euo pipefail
r=$1; exe=$2; inputs=$3; bank=$4; fixtures=$5; dest=$6
mkdir -m 700 "$dest"
cp "$fixtures/prefix.npz" "$dest/prefix.npz"
for k in p0d1 p0d2 p0d3 p0d4 p1d1 p1d2 p1d3 p1d4 suffix hole base corrupt; do
  out="$dest/$k"; mkdir "$out"
  if [[ "$k" =~ ^p([01])d([1-4])$ ]]; then
    p=${BASH_REMATCH[1]}; d=${BASH_REMATCH[2]}; pack=$bank
  else
    p=0; d=4; pack="$fixtures/fixtures/$k"
  fi
  rc=0
  systemd-run --user --quiet --scope -p MemoryMax=384M -p MemorySwapMax=0 -- \
    bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" \
    --ro-bind "$r/lib" "$r/lib" --ro-bind "$exe" "$exe" --ro-bind "$pack" "$pack" \
    --ro-bind "$inputs/inventory.txt" "$inputs/inventory.txt" --ro-bind "$inputs/inputs.u16" "$inputs/inputs.u16" \
    --bind "$out" "$out" --chdir "$out" --tmpfs /tmp \
    "$exe" prefix "$inputs/inventory.txt" "$pack" "$inputs/inputs.u16" "$p" "$d" "$out/out.bin" "$out/io.txt" \
    > "$out/run.log" 2>&1 || rc=$?
  echo "$rc" > "$out/exit.txt"
done
