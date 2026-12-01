#!/usr/bin/env bash
# GPU 0 only. Separate read-only model views; never bind either source roster to a model.
set -euo pipefail
set -C
if (( $# != 12 )); then echo 'usage: WORK SRC WSL_ROOT PYTHON SCREEN PACK MC1 SHARED MAPS CRC FIT Q4_EXE (+ HARPQ_GGUF and HARPQ_LLAMA_LIBS)' >&2; exit 2; fi
work=$1; src=$2; root=$3; py=$4; screen=$5; pack=$6; mc1=$7; shared=$8; maps=$9
crc=${10}; fit=${11}; exe=${12}
test "${CUDA_VISIBLE_DEVICES:?}" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
cd "$src"; export PYTHONPATH="$src/src:$src/scripts" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
vroot=$("$py" -c 'import sys; print(sys.prefix)')
locks="$HOME/.cache/harpq-gpu-locks"; wire="$work/inputs.i32"
pin=$("$py" -c 'from harpq.mistral_transfer import source; from pathlib import Path; import hashlib,sys
data,_=source(Path(sys.argv[1]))
with Path(sys.argv[2]).open("xb") as f: f.write(data)
print(hashlib.sha256(data).hexdigest())' "$screen" "$wire")
for arm in q4 control fit; do
  out="$work/$arm"; mkdir -m700 "$out" "$out/tmp"; export TMPDIR="$out/tmp"
  args=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$root" --unshare-net)
  paths=("$src" "$vroot" "$root/lib" "$wire")
  if [[ "$arm" == q4 ]]; then
    paths+=("$exe" "${HARPQ_GGUF:?}" "${HARPQ_LLAMA_LIBS:?}")
    cmd=(scripts/q4_mistral_gate_history.py "$wire" "$exe" "$HARPQ_GGUF" "$out")
  else
    paths+=("$pack" "$mc1" "$shared" "$maps" "$crc")
    cmd=(scripts/reference_mistral_gate_history.py "$arm" "$wire" "$pack" "$mc1" "$shared" "$maps" "$crc" "$out")
    if [[ "$arm" == fit ]]; then paths+=("$fit"); cmd+=(--fit "$fit"); fi
  fi
  for p in "${paths[@]}"; do args+=(--ro-bind "$p" "$p"); done
  args+=(--bind "$out" "$out" --bind "$locks" "$locks" --chdir "$src")
  printf 'starting %s\n' "$arm"
  systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- bwrap "${args[@]}" -- \
    /bin/bash -ec 'test ! -e "$1" && test ! -e "$2" || exit 91; shift 2; exec "$@"' _ \
    "$screen" "$(dirname "$screen")/reserve.json" "$py" -u "${cmd[@]}" --screen-inputs "$pin" >"$out/log" 2>&1
  sha256sum "$out/result.json"
done
