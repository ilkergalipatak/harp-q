#!/usr/bin/env bash
set -euo pipefail
umask 077
r=$1; d=$2; s="$d/src"; out="$d/reuse-io"; v="$r/mistral-v4-prefix-v1/bank"
b="$r/mistral-w2-first-v1/bank"; f="$r/mistral-w4-activation-v1/fit"
mkdir -m700 "$out"
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --tmpfs /mnt/c --unshare-net)
for p in "$s" "$r/model-venv" "$r/lib" "$v/catalog.json" "$v"/*.joint "$v"/*.g0 "$b/manifest.json" "$b"/*.mlp.gate_proj.g0 "$f/manifest.json" "$f/diag"/*.mlp.gate_proj.t1 "$d/reuse-plan.npz";do fs+=(--ro-bind "$p" "$p");done
cells=(2:0:fixed 4:0:fixed 2:2:fixed 4:2:fixed 2:2:last 4:2:last 2:8:fixed 4:8:fixed 2:8:last 4:8:last)
for wave in a b;do
    for ((t=0;t<10;t++));do
        i=$t; if [[ $wave == b ]];then i=$((9-t));fi
        IFS=: read -r g n policy <<< "${cells[i]}"
        file="$out/$wave-$g-$n-$policy.json"
        systemd-run --user --quiet --scope -p MemoryMax="${g}G" -p MemorySwapMax=0 -- bwrap "${fs[@]}" \
          --bind "$out" "$out" --chdir "$s" -- "$r/model-venv/bin/python" scripts/sweep_v4_reuse.py \
          "$v" "$b" "$f" "$d/reuse-plan.npz" "$file" "$g" "$n" "$policy"
        echo "completed $wave-$g-$n-$policy"
    done
done
