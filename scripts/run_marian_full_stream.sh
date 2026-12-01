#!/usr/bin/env bash
# Whole-model Marian ME1 isolated arms. A fresh output, no network or downloads.
set -euo pipefail
case "$#:${9:-}" in 7:|8:|9:--clock|9:--capacity|9:--host-tier|9:--host-clock|9:--one-gpu|9:--lower-pair|9:--device-clock|9:--unseen-quality|9:--unseen-clock) ;;
  *) echo 'ROOT SRC SIX ME1_FIXTURE FRESH_OUT CRC_SO UNPACK_SO [WMT_FREE_VIEW [--clock|--capacity|--host-tier|--host-clock|--one-gpu|--lower-pair|--device-clock]]' >&2; exit 2;; esac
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
if [[ ( ${9:-} == --capacity || ${9:-} == --host-* || ${9:-} == --one-gpu || ${9:-} == --lower-pair || ${9:-} == --device-clock || ${9:-} == --unseen-* ) && -n ${HARPQ_ME1_EXISTING_CORE:-} ]]; then
  fix=$(realpath -e "$HARPQ_ME1_EXISTING_CORE"); [[ "$fix" == "$r/"* ]]
  args=("$six" "$me" "$fix" "$lib" "$unpack"); cp "$fix/meta.json" "$v/meta.json"
else
  "${scope[@]}" "$py" "$src/scripts/marian_full_stream.py" prepare "${args[@]}" >"$v/meta.json"
  cp "$v/meta.json" "$fix/meta.json"
fi
cp "$me/manifest.json" "$v/manifest.json"
read -r mp _ < <(sha256sum "$v/meta.json")
worker=(); audit=(); extras=()
if [[ ${9:-} == --unseen-* ]]; then
  views=$(realpath -e "$8"); [[ "$views" == "$r/"* && -d "$views" ]]
elif [[ $# -ge 8 ]]; then
  view=$(realpath -e "$8"); [[ "$view" == "$r/"* ]]; cp "$view" "$v/free.json"
  worker=(--wmt "$v/free.json"); audit=(--wmt); extras=(free.json)
fi
modes=(resident stream); if [[ $# == 9 ]]; then modes+=(stream resident); fi
if [[ ${9:-} == --host-tier ]]; then modes=(stream stream stream); fi
if [[ ${9:-} == --host-clock ]]; then modes=(stream stream stream stream stream stream); fi
if [[ ${9:-} == --one-gpu ]]; then modes=(stream); fi
if [[ ${9:-} == --lower-pair ]]; then modes=(stream stream); fi
if [[ ${9:-} == --device-clock ]]; then modes=(stream stream stream stream stream stream stream stream); fi
if [[ ${9:-} == --unseen-quality ]]; then modes=(stream stream stream stream); fi
if [[ ${9:-} == --unseen-clock ]]; then modes=(stream stream stream stream stream stream stream stream); fi
for period in "${!modes[@]}"; do
  mode=${modes[period]}
  paths=("$src/src" "$src/scripts" "$r/model-venv" "$r/lib" "$unpack" "$lib" "$me/config.json"
         "$me/manifest.json" "$fix/meta.json" "$six/core/seal.json" "$six/cal-run/result.json")
  for i in {0..5}; do
    for j in {0..2}; do paths+=("$six/pack/fc2_$i.$j"); done
    if [[ $mode == stream ]]; then paths+=("$me/layer-$i.me1"); fi
  done
  if [[ $mode == resident ]]; then paths+=("$six/core/shared.pt"); else paths+=("$fix/thin.pt"); fi
  if [[ ${9:-} == --unseen-* ]]; then
    mounted="$views/free.json"
    if [[ "$9" == --unseen-quality && "$period" -ge 2 ]]; then mounted="$views/teacher.json"; fi
    paths+=("$mounted")
  elif [[ $# -ge 8 ]]; then paths+=("$v/free.json"); fi
  mounts=(); for p in "${paths[@]}"; do mounts+=(--ro-bind "$p" "$p"); done
  cmd=(scripts/marian_full_stream.py "$mode" "${args[@]}" --pin "$mp" "${worker[@]}"); name=$mode
  if [[ $# == 9 ]]; then
    script=scripts/clock_marian_full_stream.py
    if [[ $9 == --capacity || $9 == --host-tier || $9 == --one-gpu || $9 == --lower-pair ]]; then script=scripts/cap_marian_full_stream.py; fi
    cmd=("$script" "$mode" "${args[@]}" "$v/free.json" "$period"); name="p$period"
    if [[ $9 == --host-* ]]; then cmd+=(--host-tier); fi
    if [[ $9 == --one-gpu ]]; then cmd+=(--one-gpu); fi
    if [[ $9 == --lower-pair ]]; then cmd+=(--lower-pair); fi
    if [[ $9 == --device-clock ]]; then cmd+=(--device-clock); fi
    if [[ $9 == --unseen-* ]]; then cmd=("$script" "$mode" "${args[@]}" "$mounted" "$period" --unseen "${9#--unseen-}"); fi
  fi
  "${scope[@]}" bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" \
    "${mounts[@]}" --bind "$locks" "$locks" --tmpfs /tmp --setenv TMPDIR /tmp --chdir "$src" -- \
    "$py" "${cmd[@]}" >"$v/$name.json"
done
if [[ $# == 9 ]]; then
  (cd "$v"; files=(); for i in "${!modes[@]}"; do files+=("p$i.json"); done; sha256sum "${files[@]}" >periods.sha256)
  exit 0
fi
read -r rp _ < <(sha256sum "$v/resident.json"); read -r sp _ < <(sha256sum "$v/stream.json")
"$py" "$src/scripts/audit_marian_full_stream.py" "$six/core" "$v" "$mp" "$rp" "$sp" "${audit[@]}" >"$v/verified.json"
cd "$v"; files=(meta.json manifest.json resident.json stream.json verified.json "${extras[@]}")
sha256sum "${files[@]}" >archive-files.sha256
tar czf replay.tgz archive-files.sha256 "${files[@]}"
