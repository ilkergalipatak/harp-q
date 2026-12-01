#!/usr/bin/env bash
# Isolated trained-Granite evidence runner; use an already sealed pack and model.
set -euo pipefail
if [[ $# != 6 && $# != 9 ]]; then echo "ROOT SRC NATIVE_STUDY tight|wide qualify|audit-qualify|clock|compact-clock EXE_SHA (or wave32|compact32 EXE_SHA stages|extents 0|1 ORACLE_SHA)" >&2; exit 2; fi
r=$1; src=$2; gn=$3; budget=$4; phase=$5; pin=$6
ce="$gn/coalesced-v1"; d="$ce/$budget"; ww="$gn/workload16-v1"; py="$r/model-venv/bin/python"
case "$budget" in
  tight) mib=224; slots="$gn/tight16-v1/maps/frequency1.slots";;
  wide) mib=384; slots="$gn/small-cache-v1/maps/frequency2.slots";;
  *) exit 2;;
esac
posargs=(); extra_mount=()
case "$phase" in
  selected-ahead32|balanced-caps32) [[ $# == 9 && ($7 == ahead || $7 == serial) && ($8 == 0 || $8 == 1) ]] || exit 2
    ww="$gn/context32-v1"; d="$ww/selected-read-ahead-v1/$budget"; cert="$ww/frame-cert-v1/frames.hqgf1"
    if [[ $8 == 1 ]]; then d="$ww/selected-read-ahead-repeat-v1/$budget"; fi
    if [[ $phase == balanced-caps32 ]]; then
      [[ $9 =~ ^p[0-7]$ && ( ($budget == tight && $7 == ahead) || ($budget == wide && $7 == serial) ) ]] || exit 2
      d="$ww/balanced-caps-v1/$budget"; phase=selected-ahead32
    else [[ $9 =~ ^(q|p[0-3])$ ]] || exit 2; fi
    posargs=(--positions 32 --prompt-only --frame-cert "$cert"); extra_mount=(--ro-bind "$cert" "$cert")
    if [[ $7 == ahead ]]; then posargs+=(--read-ahead); fi;;
  fresh-clock32) [[ $# == 9 && ($7 == A || $7 == B) && ($8 == 0 || $8 == 1) && $9 =~ ^(q|p[0-3])$ ]] || exit 2
    ww="$gn/context32-v1"; d="$ww/frame-cert-v1/$budget"; posargs=(--positions 32 --prompt-only --observe-start)
    if [[ $7 == B ]]; then cert="$ww/frame-cert-v1/frames.hqgf1"; extra_mount=(--ro-bind "$cert" "$cert")
      posargs+=(--frame-cert "$cert"); fi;;
  cert32|cert-phase32) [[ $# == 9 && $7 == paired && ($8 == 0 || $8 == 1) &&
             $9 == fc41d3d3dee04f12323908493e2d555ddc818fcec274fe6be1634c1847a86cbb ]] || exit 2
    ww="$gn/context32-v1"; d="$ww/frame-cert-v1/$budget"; cert="$ww/frame-cert-v1/frames.hqgf1"
    if [[ $phase == cert-phase32 ]]; then [[ $8 == 0 ]] || exit 2; d="$ww/certified-phases-v1/$budget"; fi
    posargs=(--positions 32 --prompt-only --frame-cert "$cert"); extra_mount=(--ro-bind "$cert" "$cert");;
  phase32) [[ $# == 9 && $7 == paired && $8 == 0 &&
              $9 == fc41d3d3dee04f12323908493e2d555ddc818fcec274fe6be1634c1847a86cbb ]] || exit 2
    ww="$gn/context32-v1"; d="$ww/phases-v1/$budget"; posargs=(--positions 32 --prompt-only);;
  qualify|audit-qualify|clock) [[ $# == 6 ]] || exit 2;;
  pair-clock32) [[ $# == 9 && ($7 == paired || $7 == extents) && ($8 == 0 || $8 == 1) &&
                    $9 =~ ^[0-3]$ ]] || exit 2
    ww="$gn/context32-v1"; d="$ww/paired-native-v1/$budget"; posargs=(--positions 32 --prompt-only);;
  compact-clock) [[ $# == 6 ]] || exit 2
    ww="$gn/context32-v1"; d="$ww/compact-v1/$budget"; posargs=(--positions 32);;
  paired32) [[ $# == 9 && $7 == paired && ($8 == 0 || $8 == 1) &&
               $9 == ef78ce309ea9776cfd54170c2ac09cdeb65d88cebdaa6033a46825f35b5fc336 ]] || exit 2
    ww="$gn/context32-v1"; d="$ww/paired-native-v1/$budget"; posargs=(--positions 32 --prompt-only);;
  wave32|compact32|free32) [[ $# == 9 && ($7 == stages || $7 == extents) && ($8 == 0 || $8 == 1) ]] || exit 2
    ww="$gn/context32-v1"; d="$ww/$budget"; posargs=(--positions 32)
    if [[ $phase == compact32 ]]; then d="$ww/compact-v1/$budget"; fi
    if [[ $phase == free32 ]]; then
      [[ $7 == extents && $9 == ef78ce309ea9776cfd54170c2ac09cdeb65d88cebdaa6033a46825f35b5fc336 ]] || exit 2
      d="$ww/self-feed-v1/$budget"; posargs+=(--prompt-only)
    fi;;
  *) exit 2;;
esac
exe="$d/build/native/cuda/harpq_granite_full"; script="$src/scripts/granite_native_period.py"
test "$(sha256sum "$exe" | cut -c1-64)" = "$pin"
export PYTHONPATH="$src/src:$src/scripts"
wave() {
  local layout=$1 tag=$2 k=$3 rev=$4 pack out ids idpin
  if [[ $layout == stages ]]; then pack="$gn/../rtn-wire-v1/pack"; else pack="$ce/bundle"; fi
  pack=$(realpath "$pack"); ids="$ww/oracle/ids-$k-$rev.txt"; out="$d/$tag-$k"
  if [[ $phase == free32 || $phase == paired32 || $phase == phase32 || $phase == cert32 || $phase == cert-phase32 || $phase == selected-ahead32 ]]; then
    ids="$ww/self-feed-v1/prompts-$k.txt";out="$d/w$k"
    if [[ $phase != free32 ]]; then pack="$ww/paired-native-v1/bundle"; fi
    local pins=(360a1c823ce923457190011b9ef7d599e80519c1e8a99290c6e8244d346ef7e8 db923a556ba1823ac29a5eb93985d6ccfba978193e3781d5ca3e604a3125d3ec)
    idpin=${pins[$k]}; [[ $(sha256sum "$ids" | cut -c1-64) == "$idpin" ]]
    if [[ $phase == selected-ahead32 ]]; then out="$d/$tag"; fi
  elif [[ $phase == fresh-clock32 ]]; then
    local clock="$ww/cert-clock-v1"; ids="$clock/views/$k-$rev.txt"; out="$clock/$budget/$tag-$k"
    pack="$ww/paired-native-v1/bundle"; idpin=$(sha256sum "$ids" | cut -c1-64)
  elif [[ $phase == pair-clock32 ]]; then
    local clock="$ww/paired-clock-v1"
    ids="$clock/prompts-$k-$rev.txt";out="$clock/$budget/$tag-$k"
    if [[ $layout == paired ]]; then pack="$ww/paired-native-v1/bundle"; fi
    idpin=$(sha256sum "$ids" | cut -c1-64)
  else idpin=$(sha256sum "$ids" | cut -c1-64); fi
  mkdir "$out"
  systemd-run --user --quiet --scope -p MemoryMax="${mib}M" -p MemorySwapMax=0 -- \
    bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" \
    --ro-bind "$r/lib" "$r/lib" --ro-bind "$exe" "$exe" --ro-bind "$script" "$script" \
    --ro-bind "$gn/capture/inventory.txt" "$gn/capture/inventory.txt" \
    --ro-bind "$gn/full-v1/shared" "$gn/full-v1/shared" --ro-bind "$pack" "$pack" \
    --ro-bind "$slots" "$slots" --ro-bind "$ids" "$ids" --bind "$out" "$out" --chdir "$out" \
    "${extra_mount[@]}" --tmpfs /tmp --setenv TMPDIR /tmp --setenv PYTHONPATH "" /usr/bin/python3 "$script" \
    "$exe" "$gn/capture" "$pack" "$out" "$pin" --shared "$gn/full-v1/shared" --slots "$slots" \
    --pairs 5 --histories "$ids" --history-sha "$idpin" --layout "$layout" --host "$mib" "${posargs[@]}"
}
if [[ $phase == selected-ahead32 ]]; then wave paired "$9-$7" "$8" 0; exit 0; fi
if [[ $phase == fresh-clock32 ]]; then
  if [[ $9 == q ]]; then wave paired "q$7" "$8" 0; else wave paired "$9" "$8" "$(( ${9#p}%2 ))"; fi; exit 0
fi
if [[ $phase == pair-clock32 ]]; then wave "$7" "p$9" "$8" "$(( $9%2 ))"; exit 0; fi
if [[ $phase == free32 || $phase == paired32 || $phase == phase32 || $phase == cert32 || $phase == cert-phase32 ]]; then wave "$7" free "$8" 0; exit 0; fi
if [[ $phase == wave32 || $phase == compact32 ]]; then
  out="$d/q-$7-$8"; wave "$7" "q-$7" "$8" 0
  receipt=$(sha256sum "$out/period.json" | cut -c1-64)
  (set -C; "$py" "$src/scripts/audit_granite_workload.py" "$ww" "$out" \
    "$([[ $budget == tight ]] && echo frequency1 || echo frequency2)" "$8" 0 "$receipt" \
    --context32 "$9" --exe "$pin" >"$out/qualification.json")
  sha256sum "$out/qualification.json"; exit 0
fi
if [[ $phase == compact-clock ]]; then
  study="$ww/compact-v1"; cd "$study"
  sha256sum -c qualification.sha256
  oracle=ef78ce309ea9776cfd54170c2ac09cdeb65d88cebdaa6033a46825f35b5fc336
  report32() { "$py" "$src/scripts/granite_layout_report.py" "$study" "$1" "$2" --context32 "$oracle" "${@:3}"; }
  report32 qualification.sha256 qualification-pair | cmp - qualification.json
  if [[ $budget == wide ]]; then
    sha256sum -c tight/clock.sha256
    report32 tight/clock.sha256 tight --clock | cmp - tight/final.json
  fi
  for j in 0 1 2 3; do
    if [[ $j == 0 || $j == 3 ]]; then layout=stages; else layout=extents; fi
    if ((j%2)); then waves=(1 0); else waves=(0 1); fi
    for k in "${waves[@]}"; do wave "$layout" "p$j" "$k" "$((j%2))"; done
  done
  (set -C; { cat qualification.sha256; sha256sum "$budget"/p{0,1,2,3}-{0,1}/period.json; } >"$budget/clock.sha256")
  (set -C; report32 "$budget/clock.sha256" "$budget" --clock >"$budget/final.json")
  sha256sum "$budget/final.json"; exit 0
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
