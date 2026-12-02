#!/usr/bin/env bash
set -euo pipefail
umask 077
r=$1;d=$2;g=$3;s="$d/src";out="$d/cold-replay-v1-$g";crc="$r/e6-clock.lqHZpI/libharpq_clock.so"
[[ $g == 2 || $g == 4 ]] || exit 2
v="$r/mistral-v4-prefix-v1/bank";p="$d/cold-up";mkdir -m700 "$out" "$out/tmp"
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out/tmp" CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export CUBLAS_WORKSPACE_CONFIG=:4096:8 LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --tmpfs /mnt/c --unshare-net)
for f in "$s/src" "$s/scripts" "$r/model-venv" "$r/lib" "$crc" /mnt/c/Windows/System32/nvidia-smi.exe \
  "$v/catalog.json" "$v/table.page" "$v"/*.mlp.up_proj.g0 "$v"/*.joint "$p/result.json" "$p/witness.npz";do fs+=(--ro-bind "$f" "$f");done
fs+=(--bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
systemd-run --user --quiet --scope -p MemoryMax="${g}G" -p MemorySwapMax=0 -- bwrap "${fs[@]}" \
  --chdir "$s" -- "$r/model-venv/bin/python" -u scripts/replay_cold_up.py "$p" "$v" "$crc" "$out" "$g"
