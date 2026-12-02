#!/usr/bin/env bash
# Only selected read-only assets visible inside GPU worker; stdout is the evidence.
set -euo pipefail
[[ $# == 4 ]]
r=$1; s=$2; d=$3; tag=$4
m="$r/classic-marian.wPmFHU"; six="$m/six-fc2"; me="$six/encoder-stream-v1/fixture"
fix="$six/encoder-stream-v1/full-translate-v1/run/fixture"
lib="$r/e6-clock.lqHZpI/libharpq_clock.so"; unpack="$m/wmt-study/unpack-v1/build/native/cuda/libharpq_marian_unpack.so"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$s/src:$s/scripts" LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib"
paths=("$s/src" "$s/scripts" "$r/model-venv" "$r/lib" "$lib" "$unpack" "$me/manifest.json" "$me/config.json"
       "$fix/thin.pt" "$fix/meta.json" "$six/core/seal.json" "$six/cal-run/result.json")
for i in {0..5}; do paths+=("$me/layer-$i.me1"); for j in {0..2}; do paths+=("$six/pack/fc2_$i.$j"); done; done
mode=$tag; extra=()
case "$tag" in intact|late|early|repair) ;;
  matched-early|matched-late) mode=matched; ids="$d/$tag-ids.json"; read -r pin _ < <(sha256sum "$ids")
    paths+=("$ids"); extra=(--history "$ids" --pin "$pin");;
  *) exit 2;; esac
mounts=(); for f in "${paths[@]}"; do mounts+=(--ro-bind "$f" "$f"); done
locks="$(getent passwd "$(id -u)" | cut -d: -f6)/.cache/harpq-gpu-locks"; test -d "$locks"
set -C
systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- \
  bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" "${mounts[@]}" \
  --bind "$locks" "$locks" --tmpfs /tmp --setenv TMPDIR /tmp --chdir "$s" -- \
  "$r/model-venv/bin/python" scripts/profile_marian_live_gap.py "$mode" "$six" "$me" "$fix" "$lib" "$unpack" "${extra[@]}" >"$d/$tag.json"
sha256sum "$d/$tag.json"
