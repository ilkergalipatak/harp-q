#!/usr/bin/env bash
# Run AFTER the four physical receipts exist. All reference processes are offline.
set -euo pipefail
set -C
if (( $# != 13 )); then echo 'usage: WORK SOURCE ROOT PYTHON PANEL ORIGINAL MC1 SHARED MAPS CRC FIT Q4_EXE GGUF' >&2; exit 2; fi
work=$1; src=$2; root=$3; py=$4; panel=$5; original=$6; mc1=$7; shared=$8; maps=$9
crc=${10}; fit=${11}; exe=${12}; gguf=${13}
test "${CUDA_VISIBLE_DEVICES:?}" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
for tag in r00-control r00-fit r63-fit r63-control; do test -s "$work/$tag/scope-end.json" && test -s "$work/$tag/result.json"; done
cd "$src"; export PYTHONPATH="$src/src:$src/scripts" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
vroot=$("$py" -c 'import sys; print(sys.prefix)')
locks="$HOME/.cache/harpq-gpu-locks"
for arm in control fit q4; do
  out="$work/ref-$arm"; mkdir -m700 "$out" "$out/tmp"; export TMPDIR="$out/tmp"
  paths=("$src" "$vroot" "$root/lib" "$panel")
  args=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$root" --unshare-net)
  if [[ "$arm" == q4 ]]; then
    paths+=("$exe" "$gguf" "${HARPQ_LLAMA_LIBS:?}")
    argv=(scripts/q4_mistral_gate_history.py "$panel" "$exe" "$gguf" "$out")
  else
    paths+=("$original" "$mc1" "$shared" "$maps" "$crc")
    argv=(scripts/reference_mistral_gate_history.py "$arm" "$panel" "$original" "$mc1" "$shared" "$maps" "$crc" "$out")
    if [[ "$arm" == fit ]]; then paths+=("$fit"); argv+=(--fit "$fit"); fi
  fi
  for p in "${paths[@]}"; do args+=(--ro-bind "$p" "$p"); done
  args+=(--bind "$out" "$out" --bind "$locks" "$locks" --chdir "$src")
  systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- bwrap "${args[@]}" -- "$py" -u "${argv[@]}" >"$out/worker.log" 2>&1
  test -s "$out/result.json"
done
