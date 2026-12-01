#!/usr/bin/env bash
# One newly created no-swap scope per arm; hide all unrelated data under ROOT.
set -euo pipefail
cross=(); exact=(); worker=scripts/score_gate_table_dev.py
if [[ "${1:-}" == --cross ]]; then
  cross=("$2" "$3" "$4"); shift 4
elif [[ "${1:-}" == --bf16-fixed ]]; then
  exact=("$2" "$3"); shift 3; worker=scripts/score_gate_bf16_fixed.py
fi
(( $# >= 11 )) || exit 2
r=$1; src=$2; out=$3; arm=$4; py=$5; panel=$6; model=$7; original=$8; crc=$9
maps=${10}; mc1=${11}; shift 11
sources=("$src" "$("$py" -c 'import sys; print(sys.prefix)')" "$r/lib" "$panel" "$model" "$original" "$crc" "$maps" "$mc1")
extra=()
case "$arm:$#" in
  original:0) ;;
  anchor:1) sources+=("$1"); extra+=(--fit "$1");;
  table:4) sources+=("$1" "$2" "$3"); extra+=(--fit "$1" --overlay "$2" --witness "$3" --pin "$4");;
  *) exit 2;;
esac
if (( ${#cross[@]} )); then
  sources+=("${cross[1]}"); extra+=(--cross "${cross[0]}" --roster "${cross[1]}")
  if [[ ${cross[2]} != - ]]; then sources+=("${cross[2]}"); extra+=(--tapes "${cross[2]}"); fi
fi
if (( ${#exact[@]} )); then
  [[ "$arm" == original ]] || exit 2
  sources+=("${exact[@]}"); extra+=(--roster "${exact[0]}" --tapes "${exact[1]}")
fi
mkdir -m700 "$out" "$out/tmp"
export TMPDIR="$out/tmp" PYTHONPATH="$src/src:$src/scripts" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
args=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --unshare-net)
for f in "${sources[@]}"; do args+=(--ro-bind "$f" "$f"); done
args+=(--bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- \
  bwrap "${args[@]}" --chdir "$src" -- "$py" -u "$worker" "$arm" \
  "$panel" "$model" "$original" "$crc" "$maps" "$mc1" "$out" "${extra[@]}"
cd "$out"; sha256sum result.json admission.json
