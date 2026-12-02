#!/usr/bin/env bash
set -euo pipefail
umask 077
r=$1;d=$2;out="$d/$3";s="$d/src";py="$r/model-venv/bin/python"
b="$r/mistral-w2-first-v1";a="$r/mistral-w4-activation-v1";l="$r/mistral-learned-bands-v1"
pack="$r/mistral-anchor.XdKuDc/packs";crc="$r/e6-clock.lqHZpI/libharpq_clock.so";shared="$r/anchor-native.TVRyO7/shared"
history="$d/histories.i64";pin=$4
mkdir -m700 "$out" "$out/tmp"
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out/tmp" CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export CUBLAS_WORKSPACE_CONFIG=:4096:8 LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
files=("$s" "$r/lib" "$r/model-venv" "$crc" "$shared" "$history" "$pack/manifest.json" "$pack"/*.self_attn.*.{0,1,2}
    "$a/fit/manifest.json" "$a/fit/diag"/*.mlp.{up,gate}_proj.t1 "$b/bank/manifest.json" "$b/bank"/*.g0
    "$b/bank"/*.mlp.down_proj.{t1,t2,t3} "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top
    "$l/fit/manifest.json" "$l/fit"/*.coact "$l/fit"/*.freq "$l/bank" /mnt/c/Windows/System32/nvidia-smi.exe)
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --tmpfs /mnt/c --unshare-net)
for f in "${files[@]}";do fs+=(--ro-bind "$f" "$f");done
fs+=(--bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- bwrap "${fs[@]}" --chdir "$s" -- "$py" -u scripts/oracle_live_funded.py "$history" "$pack" "$shared" "$crc" "$a/fit/manifest.json" "$out" "$b/bank" "$b/side" "$l/fit" "$l/bank" "$pin" --arm "${5:-w6-23}"
