#!/usr/bin/env bash
# No timed GPU work may overlap these untimed qualification processes.
set -euo pipefail
[[ $# == 5 ]] || { echo 'ROOT SRC MARIAN STATIC_ARCHIVE CRC_LIB' >&2; exit 2; }
r=$1; src=$2; m=$3; d=$4; crc=$5; py="$r/model-venv/bin/python"; study="$m/wmt-study"
export PYTHONPATH="$src/src:$src/scripts" PYTHONDONTWRITEBYTECODE=1
cd "$d"
test ! -e matrices.json && test ! -e receipts.sha256 || exit 2
admitted=47a51184703e71b5fd8c75a8e56485cc190c4ef0c97e16ca917eec470db296fb
[[ $(sha256sum "$study/cache-v1/result.json" | cut -c1-64) == "$admitted" ]]
(set -C; "$py" "$src/scripts/audit_marian_static.py" "$m/six-fc2" >matrices.json)
matrix_pin=$(sha256sum matrices.json | cut -c1-64)
echo "Independent matrix reference: $matrix_pin"
for cell in narrow wide folded; do
  for arm in stream teacher-stream; do
    bash "$src/scripts/run_marian_cache.sh" "$r" "$src" "$m" "$d" "$cell" "$arm" "$crc" "$admitted" static
  done
done
(set -C; sha256sum {narrow,wide,folded}/{stream,teacher-stream}/manifest.json >receipts.sha256)
(set -C; "$py" "$src/scripts/audit_marian_static.py" "$d" --study "$study" --ledger receipts.sha256 \
  --matrices-sha "$matrix_pin" >result.json)
sha256sum receipts.sha256 result.json
