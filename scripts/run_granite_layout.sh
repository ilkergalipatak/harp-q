#!/usr/bin/env bash
# Isolated trained-Granite evidence runner; use an already sealed pack and model.
set -euo pipefail
if [[ $# != 6 && $# != 9 ]]; then echo "ROOT SRC NATIVE_STUDY tight|wide qualify|audit-qualify|clock EXE_SHA (or wave32 EXE_SHA stages|extents 0|1 ORACLE_SHA)" >&2; exit 2; fi
r=$1; src=$2; gn=$3; budget=$4; phase=$5; pin=$6
ce="$gn/coalesced-v1"; d="$ce/$budget"; ww="$gn/workload16-v1"; py="$r/model-venv/bin/python"
case "$budget" in
  tight) mib=224; slots="$gn/tight16-v1/maps/frequency1.slots";;
  wide) mib=384; slots="$gn/small-cache-v1/maps/frequency2.slots";;
  *) exit 2;;
esac
posargs=()
case "$phase" in
  qualify|audit-qualify|clock) [[ $# == 6 ]] || exit 2;;
  wave32) [[ $# == 9 && ($7 == stages || $7 == extents) && ($8 == 0 || $8 == 1) ]] || exit 2
    ww="$gn/context32-v1"; d="$ww/$budget"; posargs=(--positions 32);;
  *) exit 2;;
esac
exe="$d/build/native/cuda/harpq_granite_full"; script="$src/scripts/granite_native_period.py"
test "$(sha256sum "$exe" | cut -c1-64)" = "$pin"
export PYTHONPATH="$src/src:$src/scripts"
wave() {
  local layout=$1 tag=$2 k=$3 rev=$4 pack out ids idpin
  if [[ $layout == stages ]]; then pack="$gn/../rtn-wire-v1/pack"; else pack="$ce/bundle"; fi
  pack=$(realpath "$pack"); ids="$ww/oracle/ids-$k-$rev.txt"; out="$d/$tag-$k"
  idpin=$(sha256sum "$ids" | cut -c1-64); mkdir "$out"
  systemd-run --user --quiet --scope -p MemoryMax="${mib}M" -p MemorySwapMax=0 -- \
    bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" \
    --ro-bind "$r/lib" "$r/lib" --ro-bind "$exe" "$exe" --ro-bind "$script" "$script" \
    --ro-bind "$gn/capture/inventory.txt" "$gn/capture/inventory.txt" \
    --ro-bind "$gn/full-v1/shared" "$gn/full-v1/shared" --ro-bind "$pack" "$pack" \
    --ro-bind "$slots" "$slots" --ro-bind "$ids" "$ids" --bind "$out" "$out" --chdir "$out" \
    --tmpfs /tmp --setenv TMPDIR /tmp --setenv PYTHONPATH "" /usr/bin/python3 "$script" \
    "$exe" "$gn/capture" "$pack" "$out" "$pin" --shared "$gn/full-v1/shared" --slots "$slots" \
    --pairs 5 --histories "$ids" --history-sha "$idpin" --layout "$layout" --host "$mib" "${posargs[@]}"
}
if [[ $phase == wave32 ]]; then
  out="$d/q-$7-$8"; wave "$7" "q-$7" "$8" 0
  receipt=$(sha256sum "$out/period.json" | cut -c1-64)
  (set -C; "$py" "$src/scripts/audit_granite_workload.py" "$ww" "$budget/q-$7-$8" \
    "$([[ $budget == tight ]] && echo frequency1 || echo frequency2)" "$8" 0 "$receipt" \
    --context32 "$9" --exe "$pin" >"$out/qualification.json")
  sha256sum "$out/qualification.json"; exit 0
fi
report() { "$py" "$src/scripts/granite_layout_report.py" "$ce" "$1" "$budget" "${@:2}"; }
cd "$ce"
q="$d/qualification.sha256"
if [[ $phase != clock ]]; then
  if [[ $phase == qualify ]]; then
    for layout in stages extents; do for k in 0 1; do wave "$layout" "q-$layout" "$k" 0; done; done
  fi
  (set -C; sha256sum "$budget/build/native/cuda/harpq_granite_full" "$budget"/q-{stages,extents}-{0,1}/period.json >"$q")
  (set -C; report "$q" >"$d/qualification.json")
  sha256sum "$d/qualification.json"; exit 0
fi
sha256sum -c "$q"; report "$q" | cmp - "$d/qualification.json"
for j in 0 1 2 3; do
  if [[ $j == 0 || $j == 3 ]]; then layout=stages; else layout=extents; fi
  if ((j%2)); then waves=(1 0); else waves=(0 1); fi
  for k in "${waves[@]}"; do wave "$layout" "p$j" "$k" "$((j%2))"; done
done
ledger="$d/clock.sha256"
(set -C; { cat "$q"; sha256sum "$budget"/p{0,1,2,3}-{0,1}/period.json; } >"$ledger")
(set -C; report "$ledger" --clock >"$d/final.json")
sha256sum "$d/final.json"
