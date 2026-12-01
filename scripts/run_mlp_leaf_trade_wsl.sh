#!/usr/bin/env bash
# Three sequential GPU-0 jobs; mount the fit IDs, but only the seal of PROMPT_DEV.
set -euo pipefail
(( $# == 12 )) || exit 2
r=$1; src=$2; out=$3; py=$4; shift 4
sources=("$src" "$("$py" -c 'import sys; print(sys.prefix)')" "$r/lib" "$@")
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export PYTHONPATH="$src/src:$src/scripts" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8
cd "$src"; make test PYTHON="$py" > "$out/cpu.log" 2>&1
tail -4 "$out/cpu.log"
for arm in center up down; do
  dest="$out/$arm"; mkdir -m700 "$dest" "$dest/tmp"
  export TMPDIR="$dest/tmp"
  args=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --unshare-net)
  for f in "${sources[@]}"; do args+=(--ro-bind "$f" "$f"); done
  args+=(--bind "$dest" "$dest" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
  echo "starting $arm"
  systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- bwrap "${args[@]}" --chdir "$src" -- "$py" -u scripts/score_mlp_leaf_trade.py "$arm" "$@" "$dest"
  sha256sum "$dest/result.json"
done
