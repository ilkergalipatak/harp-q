#!/usr/bin/env bash
# No targets, original BF16 weights, HARP packets or external logits in the scorer.
set -euo pipefail
umask 077
r=$1; d=$2; out=$3; s="$d/src"; py="$r/model-venv/bin/python"
q="$r/anchor-allocate.LRK8uR/llama"; gg="$r/mistral-external-history-v1/private/q4.gguf"
lib="$r/anchor-allocate.LRK8uR/llama-build/bin/libggml-base.so"
ids="$r/mistral-conditional-up-v1/panel/inputs.i64"
test "$(git -C "$q" rev-parse HEAD)" = 4762ad7316dcdec20016ab5985fb46a27902204d
test -z "$(git -C "$q" status --porcelain -- gguf-py/gguf)"
mkdir -m700 "$out" "$out/tmp"
export PYTHONPATH="$s/src:$s/scripts:$q/gguf-py" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out/tmp"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8 CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --tmpfs /mnt/c --unshare-net)
for f in "$s/src" "$s/scripts" "$q/gguf-py/gguf" "$r/lib" "$r/model-venv" "$lib" "$gg" "$ids" /mnt/c/Windows/System32/nvidia-smi.exe;do
  fs+=(--ro-bind "$f" "$f")
done
fs+=(--bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
systemd-run --user --quiet --scope -p MemoryMax=4G -p MemoryHigh=3456M -p MemorySwapMax=0 -- \
  bwrap "${fs[@]}" --chdir "$s" -- "$py" -u scripts/score_gguf_control.py "$ids" "$gg" "$lib" "$out"
