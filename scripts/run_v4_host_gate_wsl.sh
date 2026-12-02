#!/usr/bin/env bash
# Gate-only benchmark. Workers cannot see the model or subsequent text.
set -euo pipefail
umask 077
r=$1; d=$2; out=$3
mkdir -m700 "$out"
s="$d/src"; a="$r/mistral-w4-activation-v1"; b="$r/mistral-w2-first-v1"
crc="$r/e6-clock.lqHZpI/libharpq_clock.so"; kernel="$b/native/native/cuda/libharpq_w2_first.so"
host="$out/gate.so"; virt="$out/pack"; mkdir "$virt"
export LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8 OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=cores OMP_DYNAMIC=false
c++ --version > "$out/compiler.txt"
c++ -O3 -ffp-contract=off -std=c++17 -shared -fPIC -fopenmp -mavx512f -mavx512dq -mf16c -mfma "$s/native/src/b1_host_gate.cpp" -o "$host"
lscpu > "$out/cpu.txt"
uname -a > "$out/uname.txt"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,uuid,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv > "$out/gpu.txt"
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --tmpfs /mnt/c --unshare-net)
for p in "$s" "$r/lib" "$r/model-venv" "$kernel" "$host" "$crc" "$a/fit/manifest.json" "$d/transfer-screen/witness.npz" /mnt/c/Windows/System32/nvidia-smi.exe; do fs+=(--ro-bind "$p" "$p"); done
for f in "$b/bank/manifest.json" "$b/bank"/*.mlp.gate_proj.g0 "$a/fit/diag"/*.mlp.gate_proj.t1; do fs+=(--ro-bind "$f" "$virt/${f##*/}"); done
fs+=(--bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
for g in 2 4; do
    dest="$out/$g"; mkdir "$dest"
    systemd-run --user --quiet --scope -p MemoryMax="${g}G" -p MemorySwapMax=0 -- bwrap "${fs[@]}" \
      --bind "$dest" "$dest" --chdir "$s" -- "$r/model-venv/bin/python" -u scripts/bench_v4_host_gate.py \
      "$g" "$virt" "$a/fit/manifest.json" "$d/transfer-screen/witness.npz" "$kernel" "$host" "$crc" "$dest/result.json"
done
