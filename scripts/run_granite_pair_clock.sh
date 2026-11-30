#!/usr/bin/env bash
# Serial independent deployment clock. Never infer admission from directory presence.
set -euo pipefail
[[ $# == 5 ]] || { echo 'ROOT SRC NATIVE_STUDY QUALIFIED_RESULT_SHA QUALIFIED_LEDGER_SHA' >&2; exit 2; }
r=$1; src=$2; gn=$3; result=$4; ledger=$5
ctx="$gn/context32-v1"; q="$ctx/paired-native-v1"; d="$ctx/paired-clock-v1"; py="$r/model-venv/bin/python"
export PYTHONPATH="$src/src:$src/scripts" PYTHONDONTWRITEBYTECODE=1
test "$(sha256sum "$q/result.json" | cut -c1-64)" = "$result"
test "$(sha256sum "$q/receipts.sha256" | cut -c1-64)" = "$ledger"
(cd "$q"; sha256sum -c receipts.sha256)
"$py" "$src/scripts/audit_granite_pair.py" "$ctx" "$q" "$q/receipts.sha256" | cmp - "$q/result.json"
mkdir "$d" "$d/tight" "$d/wide"
"$py" "$src/scripts/granite_pair_clock.py" "$ctx" "$d" --views
cd "$d"; layouts=(extents paired paired extents)
for b in tight wide; do
  exe=$(sha256sum "$q/$b/build/native/cuda/harpq_granite_full" | cut -c1-64)
  for i in 0 1 2 3; do
    waves=(0 1); if ((i%2)); then waves=(1 0); fi
    for k in "${waves[@]}"; do
      bash "$src/scripts/run_granite_layout.sh" "$r" "$src" "$gn" "$b" pair-clock32 "$exe" "${layouts[i]}" "$k" "$i"
    done
  done
done
(set -C; sha256sum {tight,wide}/p{0..3}-{0,1}/period.json >receipts.sha256)
(set -C; "$py" "$src/scripts/granite_pair_clock.py" "$ctx" "$d" --qualified-ledger-sha "$ledger" > result.json)
sha256sum receipts.sha256 result.json
