#!/usr/bin/env bash
# Whole-model Marian ME1 isolated arms. A fresh output, no network or downloads.
set -euo pipefail
[[ $# == 7 ]] || { echo 'ROOT SRC SIX ME1_FIXTURE FRESH_OUT CRC_SO UNPACK_SO' >&2; exit 2; }
r=$(realpath -e "$1"); src=$(realpath -e "$2"); six=$(realpath -e "$3"); me=$(realpath -e "$4")
v=$(realpath -m "$5"); lib=$(realpath -e "$6"); unpack=$(realpath -e "$7")
for p in "$src" "$six" "$me" "$v" "$lib" "$unpack"; do [[ "$p" == "$r/"* ]]; done
mkdir -m700 "$v"; fix="$v/fixture"; py="$r/model-venv/bin/python"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$src/src:$src/scripts" LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib"
scope=(systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 --)
locks="$(getent passwd "$(id -u)" | cut -d: -f6)/.cache/harpq-gpu-locks"; [[ -d "$locks" ]]
args=("$six" "$me" "$fix" "$lib" "$unpack")
"${scope[@]}" "$py" "$src/scripts/marian_full_stream.py" prepare "${args[@]}" >"$v/meta.json"
cp "$v/meta.json" "$fix/meta.json"; cp "$me/manifest.json" "$v/manifest.json"
read -r mp _ < <(sha256sum "$v/meta.json")
for mode in resident stream; do
  paths=("$src/src" "$src/scripts" "$r/model-venv" "$r/lib" "$unpack" "$lib" "$me/config.json"
         "$me/manifest.json" "$fix/meta.json" "$six/core/seal.json" "$six/cal-run/result.json")
  for i in {0..5}; do
    for j in {0..2}; do paths+=("$six/pack/fc2_$i.$j"); done
    if [[ $mode == stream ]]; then paths+=("$me/layer-$i.me1"); fi
  done
  if [[ $mode == resident ]]; then paths+=("$six/core/shared.pt"); else paths+=("$fix/thin.pt"); fi
  mounts=(); for p in "${paths[@]}"; do mounts+=(--ro-bind "$p" "$p"); done
  "${scope[@]}" bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" \
    "${mounts[@]}" --bind "$locks" "$locks" --tmpfs /tmp --setenv TMPDIR /tmp --chdir "$src" -- \
    "$py" scripts/marian_full_stream.py "$mode" "${args[@]}" --pin "$mp" >"$v/$mode.json"
done
read -r rp _ < <(sha256sum "$v/resident.json"); read -r sp _ < <(sha256sum "$v/stream.json")
"$py" "$src/scripts/audit_marian_full_stream.py" "$six/core" "$v" "$mp" "$rp" "$sp" >"$v/verified.json"
cd "$v"; sha256sum meta.json manifest.json resident.json stream.json verified.json >archive-files.sha256
tar czf replay.tgz archive-files.sha256 meta.json manifest.json resident.json stream.json verified.json
