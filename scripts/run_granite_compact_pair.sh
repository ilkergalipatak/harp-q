#!/usr/bin/env bash
set -euo pipefail
[[ $# == 4 ]] || { echo 'ROOT COMPACT_STUDY CRC_SO FRESH_OUT' >&2; exit 2; }
r=$(realpath -e "$1"); q=$(realpath -e "$2"); lib=$(realpath -e "$3"); out=$(realpath -m "$4")
for v in "$q" "$lib" "$out"; do [[ "$v" == "$r/"* ]]; done
f=$(dirname "$q"); old="$(dirname "$f")/rtn-wire-v1"; src="$q/src"; mkdir -m700 "$out"
locks="$(getent passwd "$(id -u)" | cut -d: -f6)/.cache/harpq-gpu-locks"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$src/src:$src/scripts" LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
pin=cdac7dc19cd25d43acc9db60d160c59cdc65bde337f8b5fcaa9a526466e807e9
for mode in original compact; do
  paths=("$src/scripts" "$src/src" "$r/model-venv" "$r/lib" "$lib" "$f/routes.json")
  if [[ "$mode" == original ]]; then paths+=("$old/pack" "$old/manifest.json")
  else paths+=("$q/pack" "$q/index.json"); fi
  mounts=(); for v in "${paths[@]}"; do mounts+=(--ro-bind "$v" "$v"); done
  systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- \
    bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" \
      "${mounts[@]}" --bind "$locks" "$locks" --tmpfs /tmp --setenv TMPDIR /tmp --chdir "$src" -- \
      "$r/model-venv/bin/python" scripts/run_granite_compact_pair.py "$q" "$lib" "$pin" "$mode" >"$out/$mode.json"
done
(cd "$out"; sha256sum original.json compact.json >workers.sha256)
