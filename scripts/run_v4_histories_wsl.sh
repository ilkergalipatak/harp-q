#!/usr/bin/env bash
# Label-free timed workers. A separate process audits the scores after all runs.
set -euo pipefail
umask 077
r=$1; d=$2; ext=$3; s="$d/src"; py="$r/model-venv/bin/python"
gpu=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export PYTHONPATH="$s/src:$s/scripts"
cd "$s"
candidate=$("$py" -c 'import json,sys; g=json.load(open(sys.argv[1]))["gates"]; assert g["4-dma"]; print("auth-4" if g["4-auth"] else "dma-overlap")' "$d/dma-final.json")
mkdir -m700 "$d/history-board"
"$py" scripts/freeze_v4_histories.py "$r/mistral-split-purchase-v1/panel/inputs.i64" "$d"
bash scripts/run_v4_reuse_q4_wsl.sh "$r" "$d" "$ext" prepare-history > "$d/history-board/toolchain.log"
for cell in 16:a:C 16:a:H 16:a:Q 48:a:Q 48:a:H 48:a:C 48:b:C 48:b:H 48:b:Q 16:b:Q 16:b:H 16:b:C;do
  IFS=: read -r row wave who <<< "$cell"; base="$d/history-board/$row-$wave-$who"
  test "$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" = 0
  nvidia-smi -i "$gpu" --query-gpu=timestamp,uuid,memory.used --format=csv,noheader,nounits -lms 250 > "$base.csv" &
  monitor=$!
  stop(){ kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; }
  trap stop EXIT
  if [[ $who == Q ]];then
    bash scripts/run_v4_reuse_q4_wsl.sh "$r" "$d" "$ext" history "$wave-4" "$row" > "$base.log" 2>&1
  else
    tag=ring; if [[ $who == C ]];then tag=$candidate;fi
    bash scripts/run_live_v4_reuse_wsl.sh "$r" "$d" 4 1 "$tag-$wave" "$row" > "$base.log" 2>&1
  fi
  stop; trap - EXIT
  echo "$cell complete"
done
