#!/usr/bin/env bash
# Full immutable GPU0 clock. The supplied archive contains only the source
# and sealed forecast at entry; failed period directories must be preserved.
set -euo pipefail
[[ $# == 5 ]] || { echo 'ROOT SRC MARIAN CLOCK_ARCHIVE CRC_LIB' >&2; exit 2; }
r=$1; src=$2; m=$3; d=$4; crc=$5; study="$m/wmt-study"; py="$r/model-venv/bin/python"
export PYTHONPATH="$src/src:$src/scripts" PYTHONDONTWRITEBYTECODE=1
forecast=270915300c6f2bcff2239122e37c41cb351818fce8d9820f327df46ff56f1633
[[ $(sha256sum "$d/forecast.json" | cut -c1-64) == "$forecast" ]]
cd "$d"
test ! -e stream && test ! -e teacher-stream && test ! -e receipts.sha256 || exit 2
exec 9>"$d/study.lock"; flock -n 9
seq=(zero narrow wide narrow wide zero wide zero narrow)
for arm in stream teacher-stream; do
  for i in "${!seq[@]}"; do
    bash "$src/scripts/run_marian_cache.sh" "$r" "$src" "$m" "$d" "${seq[i]}" "$arm" "$crc" "$forecast" "$i"
    pin=$(sha256sum "$arm/p$i/manifest.json" | cut -c1-64)
    "$py" "$src/scripts/audit_marian_clock.py" "$study" "$d" --period "$arm" "$i" "$pin"
  done
done
(set -C; sha256sum {stream,teacher-stream}/p{0..8}/manifest.json >receipts.sha256)
(set -C; "$py" "$src/scripts/audit_marian_clock.py" "$study" "$d" --ledger receipts.sha256 >result.json)
sha256sum receipts.sha256 result.json
