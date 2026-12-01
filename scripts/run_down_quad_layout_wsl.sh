#!/usr/bin/env bash
# ROOT SOURCE NEW_RUN PYTHON; qgroup fit, qpredict fit, five seals, then
# model, original pack, crc.so, up maps, MC1 pack, archived qgroup center.
set -euo pipefail
(( $# == 17 )) || exit 2
r=$1; src=$2; out=$3; py=$4; fit=$5; panel=$6; shift 6
common=("${@:1:10}"); old=${11}
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$src/src:$src/scripts" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8
cd "$src"; make test PYTHON="$py" > "$out/cpu.log" 2>&1; tail -4 "$out/cpu.log"
for mode in fit identity trained; do
  dest="$out/$mode"; mkdir -m700 "$dest" "$dest/tmp"; export TMPDIR="$dest/tmp"
  visible=("$src" "$("$py" -c 'import sys; print(sys.prefix)')" "$r/lib" "${common[@]}")
  if [[ $mode == fit ]]; then
    ids="$fit"; visible+=("$old"); extra=(--previous "$old")
  else
    ids="$panel"; visible+=("$out/fit/layout.u32"); extra=(--table "$out/fit/layout.u32" --pin "$pin")
  fi
  opts=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --unshare-net)
  for f in "${visible[@]}" "$ids"; do opts+=(--ro-bind "$f" "$f"); done
  opts+=(--bind "$dest" "$dest" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
  echo "starting $mode"
  systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- bwrap "${opts[@]}" --chdir "$src" -- "$py" -u scripts/score_down_quad_layout.py "$mode" "$ids" "${common[@]}" "$dest" "${extra[@]}"
  sha256sum "$dest/result.json"
  if [[ $mode == fit ]]; then pin=$(sha256sum "$dest/layout.u32" | cut -d' ' -f1); echo "layout $pin"; fi
done
