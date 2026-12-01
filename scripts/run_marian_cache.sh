#!/usr/bin/env bash
# One immutable WMT cell, existing assets only. Do not overlap GPU timings.
set -euo pipefail
[[ $# == 8 || $# == 9 || $# == 11 ]] || { echo 'ROOT SRC MARIAN ARCHIVE CACHE ARM CRC_LIB FORECAST_SHA [PERIOD [UNPACK_LIB UNPACK_SHA]]' >&2; exit 2; }
r=$1; src=$2; m=$3; d=$4; cell=$5; arm=$6; crc=$7; pin=$8
case "$cell" in narrow|wide);; zero) [[ $# == 9 ]] || exit 2;; folded) [[ ${9:-} == static || ${9:-} == policy[12] ]] || exit 2;; *) exit 2;; esac
case "$arm" in stream) view=free;; teacher-stream) view=teacher;; *) exit 2;; esac
if [[ ${9:-} == split[0-3] ]]; then
  [[ $arm == teacher-stream && $cell == wide && $(sha256sum "$m/wmt-study/phase-cost-v1/result.json" | cut -c1-64) == "$pin" ]]
elif [[ ${9:-} == phase[0-3] ]]; then
  [[ $arm == teacher-stream && $cell == wide && $(sha256sum "$m/wmt-study/policy-clock-v1/result.json" | cut -c1-64) == "$pin" ]]
elif [[ ${9:-} == policy[0-3] ]]; then
  [[ $(sha256sum "$m/wmt-study/static-physical-v1/result.json" | cut -c1-64) == "$pin" ]]
elif [[ ${9:-} == static ]]; then
  [[ $(sha256sum "$m/wmt-study/cache-v1/result.json" | cut -c1-64) == "$pin" ]]
else
  [[ $(sha256sum "$d/forecast.json" | cut -c1-64) == "$pin" ]]
fi
six="$m/six-fc2"; core="$six/core"; wm="$m/wmt-study/free-v1"; inp="$wm/views/$view.json"
cal="$six/cal-run/result.json"; out="$d/$cell/$arm"; extra=()
mounts=()
if [[ $# == 11 ]]; then
  [[ $cell == wide && $9 == policy[03] && $(sha256sum "${10}" | cut -c1-64) == "${11}" ]]
  mounts=(--ro-bind "${10}" "${10}"); extra+=(--unpack-lib "${10}" --unpack-sha "${11}")
fi
if [[ $cell == narrow || $cell == wide ]]; then extra+=(--cache "$cell"); fi
if [[ ${9:-} == split[0-3] ]]; then
  out="$d/p${9#split}"; extra+=(--phase-period "${9#split}" --split-fetch)
elif [[ ${9:-} == phase[0-3] ]]; then
  out="$d/p${9#phase}"; extra+=(--phase-period "${9#phase}")
elif [[ ${9:-} == policy[0-3] ]]; then
  out="$d/$arm/p${9#policy}"; extra+=(--policy-period "${9#policy}")
  if [[ $cell == folded ]]; then extra+=(--static-control folded); fi
elif [[ ${9:-} == static ]]; then
  if [[ $cell == folded ]]; then extra+=(--static-control folded)
  else [[ $cell == narrow || $cell == wide ]]; extra+=(--static-control cached); fi
elif [[ $# == 9 ]]; then
  [[ $9 =~ ^[0-8]$ ]] || exit 2
  out="$d/$arm/p$9"; extra+=(--clock-period "$9")
fi
mkdir -p "$(dirname "$out")"; mkdir "$out"
systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- \
  bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" \
    --ro-bind "$r/model-venv" "$r/model-venv" --ro-bind "$r/lib" "$r/lib" \
    --ro-bind "$src/src" "$src/src" --ro-bind "$src/scripts" "$src/scripts" \
    --ro-bind "$inp" "$inp" --ro-bind "$crc" "$crc" --ro-bind "$cal" "$cal" "${mounts[@]}" \
    --ro-bind "$core/config.json" "$core/config.json" --ro-bind "$core/seal.json" "$core/seal.json" \
    --ro-bind "$core/shared.pt" "$core/shared.pt" --ro-bind "$six/pack" "$six/pack" \
    --bind "$out" "$out" --chdir "$out" --tmpfs /tmp --setenv TMPDIR /tmp \
    --setenv HF_HUB_OFFLINE 1 --setenv PYTHONDONTWRITEBYTECODE 1 \
    --setenv CUDA_VISIBLE_DEVICES GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8 \
    --setenv CUBLAS_WORKSPACE_CONFIG :4096:8 --setenv PYTHONPATH "$src/src:$src/scripts" \
    --setenv LD_LIBRARY_PATH "$r/lib:/usr/lib/wsl/lib" \
    /bin/bash -ec 'for hidden in "$1/oracle" "$2/stream/manifest.json" "$2/teacher-stream/manifest.json" "$3/forecast.json"; do
      test ! -e "$hidden"; done; shift 3; exec "$@"' _ "$six" "$wm" "$d" \
    "$r/model-venv/bin/python" "$src/scripts/run_marian_wmt_generate.py" "$arm" \
    "$inp" "$core" "$six/pack" "$cal" "$out" --lib "$crc" "${extra[@]}"
sha256sum "$out/manifest.json"
