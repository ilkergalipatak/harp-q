#!/usr/bin/env bash
# One isolated numerical forward per arm; no new downloads or external panels.
set -euo pipefail
set -C
if (( $# != 12 )); then
  echo 'usage: WORK ROOT ARCHIVE PIN PYTHON PANEL MODEL ORIGINAL CRC MAPS MC1 ARCHIVED_CONTROL' >&2
  exit 2
fi
work=$1; root=$2; archive=$3; pin=$4; py=$5; panel=$6; model=$7; original=$8; crc=$9
maps=${10}; mc1=${11}; old=${12}; src="$work/scorer"; alt="$work/build-out/pack"
test "$(sha256sum "$archive" | cut -c1-64)" = "$pin"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$src"; export PYTHONPATH="$src/src:$src/scripts"
"$py" -m unittest discover -s tests -p test_mistral_gate_scale.py
echo "$$" > "$work/score.pid"
base=("$src" "$("$py" -c 'import sys; print(sys.prefix)')" "$root/lib" "$panel" "$model" "$original" "$crc" "$maps" "$mc1" "$old")
for arm in control candidate; do
  out="$work/$arm"; mkdir -m700 "$out" "$out/tmp"; export TMPDIR="$out/tmp"
  args=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$root" --unshare-net)
  for p in "${base[@]}"; do args+=(--ro-bind "$p" "$p"); done
  extra=()
  if [[ "$arm" == candidate ]]; then
    pid=$(<"$work/build.pid"); [[ "$pid" =~ ^[0-9]+$ ]]
    while [[ ! -s "$alt/manifest.json" ]]; do
      if [[ ! -r /proc/$pid/stat || "$(awk '{print $3}' "/proc/$pid/stat")" == Z ]]; then
        echo 'builder ended without a sealed manifest' >&2; exit 1
      fi
      sleep 5
    done
    test -s "$work/control/verified.json"
    # A logged manifest hash is emitted only after the builder closes the final file.
    built=$(awk '/^sealed manifest / {print $3}' "$work/build.log")
    test "${#built}" = 64 && test "$(sha256sum "$alt/manifest.json" | cut -c1-64)" = "$built" || exit 1
    args+=(--ro-bind "$alt" "$alt" --ro-bind "$work/control/result.json" "$work/control/result.json")
    extra+=(--alt "$alt" --alt-pin "$built" --control "$work/control/result.json")
  fi
  args+=(--bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
  systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- \
    bwrap "${args[@]}" --chdir "$src" -- "$py" -u scripts/score_mistral_gate_scale.py "$arm" \
    "$panel" "$model" "$original" "$crc" "$maps" "$mc1" "$out" "$old" "${extra[@]}"
  test -s "$out/verified.json"
done
cd "$work"; sha256sum build-out/pack/{manifest,weights}.json {control,candidate}/{result,verified}.json > receipts.sha256
