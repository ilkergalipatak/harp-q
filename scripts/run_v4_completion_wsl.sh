#!/usr/bin/env bash
# Private, existing WSL model bank; replay reads only, no model compute.
set -euo pipefail
umask 077
r=$1; d=$2; wd="$d/completion-replay-v1"; s="$d/src"; py="$r/model-venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$s/src:$s/scripts" OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=cores OMP_DYNAMIC=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
cd "$s"
cmd=(scripts/replay_v4_completions.py "$d" "$wd")
sys=(systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 --)
"${sys[@]}" "$py" "${cmd[@]}" --crc "$r/e6-clock.lqHZpI/libharpq_clock.so" > "$wd/fixture.log" 2>&1
cat "$wd/fixture.log"
for wave in a b;do
  rows=(16 48);if [[ $wave == b ]];then rows=(48 16);fi
  for row in "${rows[@]}";do
    modes=(stock barrier ready)
    if [[ $row-$wave == 48-a || $row-$wave == 16-b ]];then modes=(ready barrier stock);fi
    for mode in "${modes[@]}";do
      key="$row-$wave-$mode"; log="$wd/$key.log"; test ! -e "$log"
      echo "START $key"
      "${sys[@]}" "$py" "${cmd[@]}" --bank "$r/mistral-v4-prefix-v1/bank" --row "$row" --wave "$wave" --mode "$mode" > "$log" 2>&1 || { tail -12 "$log"; exit 1; }
    done
  done
done
echo "COMPLETE 12 role-service runs"
