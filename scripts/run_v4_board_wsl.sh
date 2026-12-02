#!/usr/bin/env bash
# Both arms on the same physical card, no host-wide monitor or cache drop.
set -euo pipefail
umask 077
r=$1;d=$2;ext=$3;s="$d/src";gpu=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
mkdir -m700 "$d/hot-board"
bash "$s/scripts/run_v4_reuse_q4_wsl.sh" "$r" "$d" "$ext" prepare-small > "$d/hot-board/toolchain.log"
for c in a-4-H a-4-Q a-2-Q a-2-H b-2-H b-2-Q b-4-Q b-4-H; do
    IFS=- read -r w g who <<< "$c"
    base="$d/hot-board/$c"
    test "$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" = 0
    nvidia-smi -i "$gpu" --query-gpu=timestamp,uuid,memory.used --format=csv,noheader,nounits -lms 250 > "$base.csv" &
    monitor=$!
    stop(){ kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; }
    trap stop EXIT
    if [[ $who == H ]];then
        bash "$s/scripts/run_live_v4_reuse_wsl.sh" "$r" "$d" "$g" 1 "board-$w" > "$base.log" 2>&1
    else
        bash "$s/scripts/run_v4_reuse_q4_wsl.sh" "$r" "$d" "$ext" small "$w-$g" > "$base.log" 2>&1
    fi
    stop;trap - EXIT
    echo "$c complete"
done
