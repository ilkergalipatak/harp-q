#!/usr/bin/env bash
# Isolated GPU 0 panel; source, weights, libraries and shell environment are already staged.
set -euo pipefail
set -C
if (( $# != 15 )); then
  echo 'usage: WORK DEP DOWN CONFIRM QUARTERS MID WSL_ROOT SWAP LANG PACKS SHARED CRC KERNEL PYTHON GGUF' >&2
  exit 2
fi
work=$1; dep=$2; down=$3; confirm=$4; quarters=$5; mid=$6
parent=$7; swap=$8; lang=$9; packs=${10}; shared=${11}; crc=${12}; kernel=${13}; py=${14}; gguf=${15}
cd "$work/src"; export PYTHONPATH="$PWD/src:$PWD/scripts"
h(){ sha256sum "$1" | cut -c1-64; }
seed=$(h "$dep/history64-v2/verified.json"); overlay=$(h "$work/panel-overlay.tgz")
test "$seed" = "${HARPQ_HISTORY_SENTINEL_SHA:?}"
test "$overlay" = "${HARPQ_HISTORY_PANEL_SHA:?}"
test "$(h "$work/q4/score")" = 86280600a646200f4f68b877558565d8b8a99cc0a719ad7d58d3abbd7c232e97
"$py" -m unittest discover -s tests -p test_mc1_decode_history.py
"$py" -u scripts/launch_qcompact.py down-free4 "$parent" "$work" "$swap" "$lang" "$packs" "$shared" "$crc" "$kernel" \
  --down-study "$down" --mc1-quarters --mc1-decode-panel "$seed" --quality-panels \
  "$confirm/panels/ids.npy" "$confirm/second-source-score-v1/panels/ids.npy" > "$work/physical.log" 2>&1
"$py" scripts/score_mc1_history_q4.py "$work/q4" "$confirm" "$work/q4/score" "$gguf" --panel
(cd "$work"; sha256sum history-worker-v2.tgz panel-overlay.tgz g2-*/{result,scope-start,scope-end}.json q4/source.json q4/score > receipts.sha256)
pin=$(h "$work/receipts.sha256")
"$py" scripts/audit_mc1_decode_history.py "$work" "$dep" "$dep/long-reference-v1" "$down/external-v1" \
  "$confirm" "$quarters" "$mid" "$pin" --panel "$seed" "$overlay" > "$work/report.pending.json"
ln "$work/report.pending.json" "$work/verified.json"
(cd "$work"; tar czf replay.tgz history-worker-v2.tgz panel-overlay.tgz receipts.sha256 verified.json \
  g2-*/{result,scope-start,scope-end}.json g2-*/teacher.npz q4/*; sha256sum verified.json replay.tgz receipts.sha256)
