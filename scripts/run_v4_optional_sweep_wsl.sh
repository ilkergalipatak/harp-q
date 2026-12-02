#!/usr/bin/env bash
set -euo pipefail
umask 077
r=$1;d=$2;s="$d/src";v="$r/mistral-v4-prefix-v1/bank"
t="$r/mistral-split-purchase-v1/split-direct/result.json";out="$d/host-gate-v4-io"
mkdir -m700 "$out"
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --tmpfs /mnt/c --unshare-net)
for f in "$s" "$r/lib" "$r/model-venv" "$v/catalog.json" "$v"/*.joint "$t";do fs+=(--ro-bind "$f" "$f");done
for cell in a-1 b-8 c-8 d-1;do
    systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- bwrap "${fs[@]}" \
        --bind "$out" "$out" --chdir "$s" -- "$r/model-venv/bin/python" scripts/sweep_v4_optional.py \
        "$v" "$t" "$out/$cell.json" "${cell#*-}"
done
