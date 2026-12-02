#!/usr/bin/env bash
set -euo pipefail
umask 077
r=$1; d=$2; wd="$d/completion-replay-v1"; s="$d/src"; py="$r/model-venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$s/src:$s/scripts" OMP_PROC_BIND=spread OMP_PLACES=cores OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
cd "$s"
"$py" -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["qualifies_live"])' "$wd/replay.json"
systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" scripts/qualify_v4_ready_live.py "$d" "$r/e6-clock.lqHZpI/libharpq_clock.so" > "$wd/fixture-live.log" 2>&1 || { tail -12 "$wd/fixture-live.log";exit 1; }
cat "$wd/fixture-live.log"
for cell in 16:a:stock 16:a:ready 48:a:ready 48:a:stock 48:b:stock 48:b:ready 16:b:ready 16:b:stock;do
  IFS=: read -r row wave mode <<< "$cell"; log="$wd/live-$row-$wave-$mode.log"
  test ! -e "$log"; echo "START $cell"
  bash scripts/run_live_v4_reuse_wsl.sh "$r" "$d" 4 1 "join-$mode-$wave" "$row" > "$log" 2>&1 || { tail -18 "$log";exit 1; }
done
echo "COMPLETE 8 live Mistral runs"
