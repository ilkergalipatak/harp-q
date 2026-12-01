#!/usr/bin/env bash
# Three physically isolated cold-payload arms. No service clock.
set -euo pipefail
[[ $# == 4 ]] || { echo 'ROOT STUDY CRC_SO FRESH_OUT' >&2; exit 2; }
r=$(realpath -e "$1"); f=$(realpath -e "$2"); lib=$(realpath -e "$3"); out=$(realpath -m "$4")
for v in "$f" "$lib" "$out"; do [[ "$v" == "$r/"* ]]; done
src="$f/src"; py="$r/model-venv/bin/python"; old="$(dirname "$f")/rtn-wire-v1"; mkdir -m700 "$out"
locks="$(getent passwd "$(id -u)" | cut -d: -f6)/.cache/harpq-gpu-locks"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$src/src:$src/scripts" LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
routes=7a8474955dc48b1b2c3d46bb7333f249de55264372afd8e6b46e6db32c766179
images=cccd68da0e0ee15793e4b6a0d1d757ffdde7e13b20b1155a42a0ec3348a84c5d
for mode in progressive single dual; do
  paths=("$src/scripts" "$src/src" "$r/model-venv" "$r/lib" "$lib" "$f/routes.json")
  if [[ "$mode" == progressive ]]; then paths+=("$old/pack" "$old/manifest.json")
  else paths+=("$f/8" "$f/images.json"); if [[ "$mode" == dual ]]; then paths+=("$f/6"); fi; fi
  mounts=(); for v in "${paths[@]}"; do mounts+=(--ro-bind "$v" "$v"); done
  systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- \
    bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" \
      "${mounts[@]}" --bind "$locks" "$locks" --tmpfs /tmp --setenv TMPDIR /tmp --chdir "$src" -- \
      "$py" scripts/run_granite_flat_control.py "$mode" "$f" "$lib" "$routes" "$images" >"$out/$mode.json"
done
(cd "$out"; sha256sum progressive.json single.json dual.json >workers.sha256)
