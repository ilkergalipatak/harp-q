#!/usr/bin/env bash
# Linux only. Does not start MPS, allocate disk, fetch weights, or configure the host.
# Run from the source tree; all path arguments must be absolute (including PYTHON).
set -euo pipefail
if [[ $# != 16 ]]; then
    echo "usage: bash $0 identity|cap|identity-q4-own harp|q4 2|4 4|32 WEIGHTS BIN CAL CRC FUSED NEW_OUT SEAL_SHA BF16_A BF16_B GGUF_SOURCE PACK_SOURCE SHARED_SOURCE" >&2
    exit 2
fi
mode=$1 arm=$2 gib=$3 horizon=$4 weights=$5 bin=$6 cal=$7 crc=$8 fused=$9
shift 9
out=$1 seal=$2; shift 2
: "${PYTHON:?absolute interpreter path required}" "${TMPDIR:?private existing scratch required}" "${CUDA_VISIBLE_DEVICES:?one full GPU UUID required}"
extra=(); if [[ $mode == identity-q4-own ]]; then
    [[ $arm == q4 && $horizon == 4 ]] || exit 2
    mode=identity; extra=(--q4-own)
else
    exec </dev/null
fi
[[ $mode =~ ^(identity|cap)$ && $arm =~ ^(harp|q4)$ && $gib =~ ^(2|4)$ && $horizon =~ ^(4|32)$ ]] || exit 2
if [[ $mode == cap ]]; then
    : "${CUDA_MPS_PIPE_DIRECTORY:?preconfigured private MPS required}"
    [[ $(uname -s) == Linux && ! $(uname -r) =~ [Mm]icrosoft|[Ww][Ss][Ll] ]] || { echo 'cap requires native Linux' >&2; exit 2; }
fi
locks="$HOME/.cache/harpq-gpu-locks"
outdir=$(dirname -- "$out")
[[ ! -e $out && -d $outdir && -d $locks && -d $TMPDIR && $out == /* && $outdir != / ]] || exit 2
args=(--ro-bind / / --dev-bind /dev /dev --proc /proc)
if (( ${#extra[@]} )); then args+=(--unshare-net); fi
for orig in "$@"; do
    [[ $orig == /* && $orig != / && -d $orig ]] || exit 2
    args+=(--tmpfs "$orig")
done
args+=(--bind "$locks" "$locks" --bind "$outdir" "$outdir" --bind "$TMPDIR" "$TMPDIR")
export PYTHONPATH="src:scripts" PYTHONDONTWRITEBYTECODE=1
exec systemd-run --user --quiet --scope -p "MemoryMax=${gib}G" -p MemorySwapMax=0 -- \
    bwrap "${args[@]}" -- "$PYTHON" -u scripts/qualify_anchor_clients.py "$mode" "$arm" "$gib" \
    "$weights" "$bin" "$cal" "$crc" "$fused" "$out" "$seal" "$@" --phases --horizon "$horizon" "${extra[@]}"
