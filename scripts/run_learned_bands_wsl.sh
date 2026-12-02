#!/usr/bin/env bash
set -euo pipefail
umask 077
phase=$1;r=$2;d=$3;s="$d/src";py="$r/model-venv/bin/python"
b="$r/mistral-w2-first-v1";a="$r/mistral-w4-activation-v1";pack="$r/mistral-anchor.XdKuDc/packs"
model="$r/dense-mistral-goal.4mPGTo/model";crc="$r/e6-clock.lqHZpI/libharpq_clock.so"
ids="$r/mistral-ffn-floor-v1/inputs.i64";shared="$r/anchor-native.TVRyO7/shared";out="$d/$phase"
srcs=("$s" "$r/model-venv" "$r/lib" "$crc" "$pack/manifest.json");gib=4;aliases=()
case "$phase" in
gate-q4)
    ex="$r/mistral-external-history-v1";libs="$r/anchor-allocate.LRK8uR/llama-build/bin"
    srcs+=("$d/check-inputs.i64" "$ex/control" "$ex/toolchain.sha256" "$libs" "$ex/private/q4.gguf")
    args=(scripts/learned_gate_external.py "$d/check-inputs.i64" "$ex/toolchain.sha256" "$ex/control" "$ex/private/q4.gguf" "$out");;
io-[1-4])
    case "$phase" in io-[23]) gib=2;; esac
    srcs+=("$b/bank/manifest.json" "$b/bank"/*.mlp.gate_proj.g0 "$a/fit/manifest.json" "$a/fit/diag"/*.mlp.gate_proj.t1
           "$pack"/*.self_attn.*.{0,1,2,3} "$d/bank" "$d/score/result.json" "$d/score/witness.npz")
    args=(scripts/sweep_learned_bands.py "$pack" "$b/bank" "$a/fit" "$d/bank" "$d/score" "$out/receipt.json" "$gib")
    if [[ $phase == io-3 || $phase == io-4 ]];then args+=(--reverse);fi;;
physical|fallback)
    srcs+=("$d/score/result.json" "$d/score/witness.npz" "$d/fit/manifest.json" "$d/fit"/*.coact "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top
           "$d/bank/catalog.json" "$d/bank"/*.g0)
    args=(scripts/replay_learned_bands.py "$d/fit" "$d/bank" "$b/side" "$d/score" "$crc" "$out" "$4")
    for f in "$d/bank"/*.joint; do
        if [[ $phase == fallback && $f == */L00.joint ]];then continue;fi
        if [[ $phase == fallback && $f == */L17.joint ]];then aliases+=(--ro-bind "$d/bank/L18.joint" "$f"); else srcs+=("$f");fi
    done
    if [[ $phase == fallback ]];then args+=(--faults);fi;;
score|gate|isolate|isolate-gate)
    if [[ $phase == *gate ]];then ids="$d/check-inputs.i64";fi
    srcs+=("$ids" "$shared" "$a/fit/manifest.json" "$a/fit/diag"/*.mlp.{up,gate}_proj.t1 "$pack"/*.self_attn.*.{0,1,2,3}
           "$b/bank/manifest.json" "$b/bank"/*.g0 "$b/bank"/*.mlp.down_proj.{t1,t2,t3} "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top
           "$d/fit/manifest.json" "$d/fit"/*.coact "$d/fit"/*.freq "$d/bank")
    args=(scripts/score_learned_bands.py "$ids" "$pack" "$shared" "$crc" "$a/fit/manifest.json" "$out" "$b/bank" "$b/side" "$d/fit" "$d/bank" "$4")
    if [[ $phase == *gate ]];then args+=(--gate);fi
    if [[ $phase == isolate* ]];then args+=(--isolate);fi;;
bank)
    srcs+=("$model"/model-0000{1,2}-of-00002.safetensors "$d/fit/manifest.json" "$d/fit"/*.coact "$b/bank/manifest.json" "$b/bank"/*.mlp.up_proj.g0 "$a/fit/manifest.json" "$a/fit/diag"/*.mlp.up_proj.t1)
    args=(scripts/pack_learned_bands.py "$model" "$b/bank" "$a/fit" "$d/fit" "$crc" "$out");;
fit)
    f="$a/panel/fit.npy";srcs+=("$f" "$model"/model-0000{1,2}-of-00002.safetensors)
    args=(scripts/fit_learned_bands.py "$f" "$pack/manifest.json" "$model" "$out");;
*) exit 2;;
esac
mkdir -m700 "$out" "$out/tmp"
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out/tmp"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8 CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ $phase == gate-q4 ]];then export LD_LIBRARY_PATH="$libs:$LD_LIBRARY_PATH";fi
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --unshare-net)
for p in "${srcs[@]}";do fs+=(--ro-bind "$p" "$p");done
fs+=("${aliases[@]}" --bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
systemd-run --user --quiet --scope -p MemoryMax="${gib}G" -p MemorySwapMax=0 -- bwrap "${fs[@]}" --chdir "$s" -- "$py" -u "${args[@]}"
