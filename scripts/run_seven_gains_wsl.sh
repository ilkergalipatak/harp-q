#!/usr/bin/env bash
set -euo pipefail
umask 077
phase=$1;r=$2;d=$3;s="$d/src";py="$r/model-venv/bin/python";out="$d/$phase"
b="$r/mistral-w2-first-v1";a="$r/mistral-w4-activation-v1";l="$r/mistral-learned-bands-v1"
pack="$r/mistral-anchor.XdKuDc/packs";crc="$r/e6-clock.lqHZpI/libharpq_clock.so";shared="$r/anchor-native.TVRyO7/shared"
inputs="$r/mistral-ffn-floor-v1/inputs.i64";srcs=("$s" "$r/model-venv" "$r/lib" "$crc" "$pack/manifest.json")
aliases=();gib=4
case "$phase" in
ladder-op)
    sc="$d/ladder"
    srcs+=("$sc/result.json" "$sc/witness.npz" "$l/bank" "$l/fit/manifest.json" "$l/fit"/*.coact
        "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top)
    args=(scripts/replay_leaf_ladder.py "$sc" "$l/bank" "$l/fit" "$b/side" "$crc" "$out" "$4");;
swap-op|swap-io-[1-4])
    ref="$d/swap-paid"
    srcs+=("$ref/result.json" "$ref/witness.npz" "$l/bank")
    if [[ $phase == swap-op ]];then
        srcs+=("$l/fit/manifest.json" "$l/fit"/*.coact "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top)
        args=(scripts/replay_learned_bands.py "$l/fit" "$l/bank" "$b/side" "$ref" "$crc" "$out" "$4" --funded)
    else
        case "$phase" in swap-io-[23]) gib=2;; esac
        srcs+=("$b/bank/manifest.json" "$b/bank"/*.mlp.gate_proj.g0 "$a/fit/manifest.json" "$a/fit/diag"/*.mlp.gate_proj.t1 "$pack"/*.self_attn.*.{0,1,2})
        args=(scripts/sweep_learned_bands.py "$pack" "$b/bank" "$a/fit" "$l/bank" "$ref" "$out/receipt.json" "$gib" --funded-score "$4")
        if [[ $phase == swap-io-3 || $phase == swap-io-4 ]];then args+=(--reverse);fi
    fi;;
physical|faults)
    srcs+=("$d/score/result.json" "$d/score/witness.npz" "$d/fit/manifest.json" "$l/fit/manifest.json" "$l/fit"/*.coact
        "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top "$l/bank/catalog.json" "$l/bank"/*.g0)
    for f in "$l/bank"/*.joint "$d/fit"/*.gain;do
        case "$phase:$f" in
        faults:*/L00.joint|faults:*/L00.gain) continue;;
        faults:*/L17.joint) aliases+=(--ro-bind "$l/bank/L18.joint" "$f");;
        *) srcs+=("$f");; esac
    done
    args=(scripts/replay_learned_bands.py "$l/fit" "$l/bank" "$b/side" "$d/score" "$crc" "$out" "$4" --gains "$d/fit")
    if [[ $phase == faults ]];then args+=(--faults);fi;;
io-[1-4])
    case "$phase" in io-[23]) gib=2;; esac
    srcs+=("$b/bank/manifest.json" "$b/bank"/*.mlp.gate_proj.g0 "$a/fit/manifest.json" "$a/fit/diag"/*.mlp.gate_proj.t1
        "$pack"/*.self_attn.*.{0,1,2,3} "$l/bank" "$d/score/result.json" "$d/score/witness.npz")
    args=(scripts/sweep_learned_bands.py "$pack" "$b/bank" "$a/fit" "$l/bank" "$d/score" "$out/receipt.json" "$gib" --gain-score "$4")
    if [[ $phase == io-3 || $phase == io-4 ]];then args+=(--reverse);fi;;
fit|score|gate|swap|swap-gate|swap-paid|unit-score|unit-gate|ladder|ladder-gate|patch-screen|patch-fit|patch-score|patch-gate|patch-hybrid|patch-hybrid-gate)
    case "$phase" in fit|patch-screen|patch-fit) inputs="$a/panel/fit.npy";; *gate) inputs="$l/check-inputs.i64";; esac
    srcs+=("$inputs" "$shared" "$a/fit/manifest.json" "$a/fit/diag"/*.mlp.{up,gate}_proj.t1 "$pack"/*.self_attn.*.{0,1,2}
        "$b/bank/manifest.json" "$b/bank"/*.g0 "$b/bank"/*.mlp.down_proj.{t1,t2,t3} "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top
        "$l/fit/manifest.json" "$l/fit"/*.coact "$l/fit"/*.freq "$l/bank")
    args=(scripts/seven_gain_study.py "$phase" "$inputs" "$pack" "$shared" "$crc" "$a/fit/manifest.json" "$out" "$b/bank" "$b/side" "$l/fit" "$l/bank" "$d/fit")
    if [[ $phase != swap-paid && $phase != ladder* && $phase != patch-* ]];then srcs+=("$pack"/*.self_attn.*.3);fi
    if [[ $phase == patch-screen || $phase == patch-fit ]];then
        args=(scripts/screen_block_patch.py "$inputs" "$pack" "$shared" "$crc" "$a/fit/manifest.json" "$out" "$b/bank" "$b/side" "$l/fit" "$l/bank")
        if [[ $phase == patch-fit ]];then args+=(--all-layers);fi
    elif [[ $phase == patch-* ]];then
        srcs+=("$d/patch-fit/result.json" "$d/patch-fit"/*.patch)
        args=(scripts/score_block_patch.py "$inputs" "$pack" "$shared" "$crc" "$a/fit/manifest.json" "$out" "$b/bank" "$b/side" "$l/fit" "$l/bank" "$d/patch-fit" "$4")
        if [[ $phase == *gate ]];then args+=(--gate);fi
        if [[ $phase == patch-hybrid* ]];then args+=(--hybrid);fi
    elif [[ $phase == ladder* ]];then
        args=(scripts/score_leaf_ladder.py "$inputs" "$pack" "$shared" "$crc" "$a/fit/manifest.json" "$out" "$b/bank" "$b/side" "$l/fit" "$l/bank")
        if [[ $phase == ladder-gate ]];then args+=(--gate);fi
    elif [[ $phase == swap* ]];then
        args=(scripts/attention_funded_bands.py "$inputs" "$pack" "$shared" "$crc" "$a/fit/manifest.json" "$out" "$b/bank" "$b/side" "$l/fit" "$l/bank")
        if [[ $phase == swap-gate ]];then args+=(--gate);elif [[ $phase == swap-paid ]];then args+=(--restricted);fi
    elif [[ $phase == unit-* ]];then
        srcs+=("$d/unit/manifest.json" "$d/unit"/*.gain)
        args=(scripts/seven_gain_study.py "${phase#unit-}" "$inputs" "$pack" "$shared" "$crc" "$a/fit/manifest.json" "$out" "$b/bank" "$b/side" "$l/fit" "$l/bank" "$d/unit" --table-pin "$4" --unit)
    elif [[ $phase != fit ]];then srcs+=("$d/fit/manifest.json" "$d/fit"/*.gain);args+=(--table-pin "$4");fi;;
*) exit 2;;
esac
mkdir -m700 "$out" "$out/tmp"
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out/tmp"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8 CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --unshare-net)
if [[ $phase == ladder* || $phase == patch-* ]];then
    sm=/mnt/c/Windows/System32/nvidia-smi.exe
    fs+=(--tmpfs /mnt/c --ro-bind "$sm" "$sm")
fi
for p in "${srcs[@]}";do fs+=(--ro-bind "$p" "$p");done
fs+=("${aliases[@]}" --bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
systemd-run --user --quiet --scope -p MemoryMax="${gib}G" -p MemorySwapMax=0 -- bwrap "${fs[@]}" --chdir "$s" -- "$py" -u "${args[@]}"
