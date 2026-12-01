#!/usr/bin/env bash
# ROOT SOURCE NEW_RUN PYTHON, then fit IDs, four seals, model, HQRA, CRC, maps, MC1.
set -euo pipefail
(( $# == 14 )) || exit 2
r=$1; src=$2; out=$3; py=$4; shift 4
sources=("$src" "$("$py" -c 'import sys; print(sys.prefix)')" "$r/lib" "$@")
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$src/src:$src/scripts" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8
cd "$src"; make test PYTHON="$py" > "$out/cpu.log" 2>&1; tail -4 "$out/cpu.log"
for mode in capture replay exact selected omitted full_upper; do
  dest="$out/$mode"; mkdir -m700 "$dest" "$dest/tmp"; export TMPDIR="$dest/tmp"
  opts=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --unshare-net); extra=()
  for f in "${sources[@]}"; do opts+=(--ro-bind "$f" "$f"); done
  if [[ $mode != capture ]]; then
    f="$out/capture/tapes"; opts+=(--ro-bind "$f" "$f"); extra=(--tapes "$f" --pin "$tape")
  fi
  opts+=(--bind "$dest" "$dest" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
  echo "starting $mode"
  systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- bwrap "${opts[@]}" --chdir "$src" -- "$py" -u scripts/score_down_fixed_headroom.py "$mode" "$@" "$dest" "${extra[@]}"
  sha256sum "$dest/result.json"
  if [[ $mode == capture ]]; then tape=$(sha256sum "$dest/tapes/roster.json" | cut -d' ' -f1); echo "tape $tape"; fi
  if [[ $mode == replay ]]; then
    "$py" -c 'import sys,json;from pathlib import Path
a,b=[json.loads((Path(sys.argv[1])/m/"result.json").read_bytes()) for m in ("capture","replay")]
if a["scope"]==b["scope"] or any(a[k]!=b[k] for k in ("target_losses","routes","boot","model_stage_bytes")):raise ValueError("fixed route replay mismatch")' "$out"
    echo "replay identical"
  fi
done
