#!/usr/bin/env bash
set -euo pipefail
umask 077
phase=$1;r=$2;d=$3;s="$d/src";out="$d/$phase";py="$r/model-venv/bin/python"
if [[ $phase == replica-* ]];then
    phase=${phase#replica-};case $phase in scalar|v4|q4|coverage);; *) exit 2;; esac
    d="$d/replica";out="$d/$phase"
fi
v="$r/mistral-v4-prefix-v1/bank";l="$r/mistral-learned-bands-v1";b="$r/mistral-w2-first-v1"
a="$r/mistral-w4-activation-v1";crc="$r/e6-clock.lqHZpI/libharpq_clock.so";model="$r/dense-mistral-goal.4mPGTo/model"
pack="$r/mistral-anchor.XdKuDc/packs";shared="$r/anchor-native.TVRyO7/shared"
files=("$s" "$r/lib" "$r/model-venv" "$crc" /mnt/c/Windows/System32/nvidia-smi.exe "$l/fit/manifest.json" "$l/fit"/*.coact)
case "$phase" in
q4) ex="$r/mistral-external-history-v1";libs="$r/anchor-allocate.LRK8uR/llama-build/bin"
    files=("$s" "$r/lib" "$r/model-venv" /mnt/c/Windows/System32/nvidia-smi.exe "$d/panel/inputs.i64" "$ex/toolchain.sha256"
           "$ex/control" "$ex/private/q4.gguf" "$libs")
    args=(scripts/learned_gate_external.py "$d/panel/inputs.i64" "$ex/toolchain.sha256" "$ex/control" "$ex/private/q4.gguf" "$out" --conditional-replica);;
fit) files+=("$model"/model-0000{1,2}-of-00002.safetensors "$v/catalog.json" "$v/table.page" "$v"/*.mlp.up_proj.g0 "$v"/*.joint)
    args=(scripts/fit_conditional_up.py "$model" "$v" "$l/fit" "$crc" "$out");;
v4|conditional|scalar|coverage)
    ids="$d/panel/inputs.i64"
    files+=("$ids" "$shared" "$pack/manifest.json" "$pack"/*.self_attn.*.{0,1,2} "$b/bank/manifest.json"
            "$b/bank"/*.mlp.gate_proj.g0 "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top "$a/fit/manifest.json"
            "$a/fit/diag"/*.mlp.gate_proj.t1)
    if [[ $phase == scalar ]];then
        files+=("$l/bank" "$l/fit"/*.freq "$b/bank"/*.mlp.{up,down}_proj.g0 "$b/bank"/*.mlp.down_proj.{t1,t2,t3} "$a/fit/diag"/*.mlp.up_proj.t1)
    else files+=("$v");fi
    args=(scripts/score_conditional_up.py "$ids" "$pack" "$shared" "$crc" "$a/fit/manifest.json" "$out" "$b/bank" "$b/side" "$l/fit" "$v" "$l/bank" "$phase" "$4")
    if [[ $phase == conditional ]];then files+=("$d/fit/up.table");args+=(--table "$d/fit/up.table" --table-pin "$5");fi;;
*) exit 2;;
esac
mkdir -m700 "$out" "$out/tmp"
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out/tmp" CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export CUBLAS_WORKSPACE_CONFIG=:4096:8 LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
if [[ $phase == q4 ]];then export LD_LIBRARY_PATH="$libs:$LD_LIBRARY_PATH";fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --tmpfs /mnt/c --unshare-net)
for f in "${files[@]}";do fs+=(--ro-bind "$f" "$f");done
fs+=(--bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
mem=(-p MemoryMax=4G -p MemorySwapMax=0)
# Start reclaim before the hard wall: WSL can briefly charge >memory.max
# while faulting the Q4 mmap. Keep the same strict admission test on peak.
if [[ $phase == q4 ]];then mem+=(-p MemoryHigh=3584M);fi
systemd-run --user --quiet --scope "${mem[@]}" -- bwrap "${fs[@]}" --chdir "$s" -- "$py" -u "${args[@]}"
