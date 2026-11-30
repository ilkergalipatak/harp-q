#!/usr/bin/env bash
# Archived source, existing WMT views and weights only. Never reuse a period.
set -euo pipefail
[[ $# == 5 ]] || { echo 'ROOT SRC MARIAN FRESH_ARCHIVE CRC_LIB' >&2; exit 2; }
r=$1; src=$2; m=$3; d=$4; crc=$5
cd "$d"
test ! -e stream && test ! -e teacher-stream && test ! -e receipts.sha256 || exit 2
exec 9>"$d/study.lock"; flock -n 9
seq=(wide folded folded wide)
pin=a40e7d00036ab6bbad2b36449bedd130c376b8bb22355934d590e91610a62d57
for arm in stream teacher-stream; do
  for i in "${!seq[@]}"; do
    bash "$src/scripts/run_marian_cache.sh" "$r" "$src" "$m" "$d" "${seq[i]}" "$arm" "$crc" "$pin" "policy$i"
  done
done
(set -C; sha256sum {stream,teacher-stream}/p{0..3}/manifest.json >receipts.sha256)
sha256sum receipts.sha256
