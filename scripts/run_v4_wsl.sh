#!/usr/bin/env bash
set -euo pipefail
umask 077
phase=$1;r=$2;d=$3;s="$d/src";py="$r/model-venv/bin/python";out="$d/$phase"
l="$r/mistral-learned-bands-v1";model="$r/dense-mistral-goal.4mPGTo/model";b="$r/mistral-w2-first-v1"
crc="$r/e6-clock.lqHZpI/libharpq_clock.so"
files=("$s" "$r/model-venv" "$r/lib" "$crc" /mnt/c/Windows/System32/nvidia-smi.exe);aliases=()
case "$phase" in
sample) files+=("$model"/model-0000{1,2}-of-00002.safetensors "$l/bank" "$l/fit/manifest.json" "$l/fit"/*.coact
                "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top)
        args=(scripts/preflight_v4.py "$model" "$l/bank" "$l/fit" "$b/side" "$crc" "$out");;
bank) files+=("$model"/model-0000{1,2}-of-00002.safetensors "$l/fit/manifest.json" "$l/fit"/*.coact "$d/sample/table.page")
      args=(scripts/pack_v4_bank.py "$model" "$l/fit" "$d/sample/table.page" "$crc" "$out");;
select|dev|gate)
    pack="$r/mistral-anchor.XdKuDc/packs";shared="$r/anchor-native.TVRyO7/shared";a="$r/mistral-w4-activation-v1"
    case "$phase" in select) input="$r/mistral-midpoint-base-v1/select.i64";; dev) input="$r/mistral-ffn-floor-v1/inputs.i64";; gate) input="$l/check-inputs.i64";; esac
    files+=("$input" "$shared" "$pack/manifest.json" "$pack"/*.self_attn.*.{0,1,2} "$d/bank" "$l/fit/manifest.json" "$l/fit"/*.coact
           "$b/bank/manifest.json" "$b/bank"/*.mlp.gate_proj.g0 "$a/fit/manifest.json" "$a/fit/diag"/*.mlp.gate_proj.t1
           "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top)
    args=(scripts/score_v4_bank.py "$input" "$pack" "$shared" "$crc" "$a/fit/manifest.json" "$out" "$b/bank" "$b/side" "$l/fit" "$d/bank" "$4" "$phase");;
operator|faults)
    files+=("$d/bank/catalog.json" "$d/bank/table.page" "$d/bank"/*.g0 "$l/fit/manifest.json" "$l/fit"/*.coact
            "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top "$d/select/result.json" "$d/select/witness.npz")
    for f in "$d/bank"/*.joint;do
        if [[ $phase == faults && ${f##*/} == L00.joint ]];then continue;fi
        if [[ $phase == faults && ${f##*/} == L17.joint ]];then aliases+=(--ro-bind "$d/bank/L18.joint" "$f");else files+=("$f");fi
    done
    args=(scripts/replay_v4_bank.py "$d/bank" "$l/fit" "$b/side" "$d/select" "$crc" "$out" "$4")
    if [[ $phase == faults ]];then args+=(--faults);fi;;
*) exit 2;;
esac
mkdir -m700 "$out" "$out/tmp"
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out/tmp" CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export CUBLAS_WORKSPACE_CONFIG=:4096:8 LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --tmpfs /mnt/c --unshare-net)
for f in "${files[@]}";do fs+=(--ro-bind "$f" "$f");done
fs+=("${aliases[@]}" --bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- bwrap "${fs[@]}" --chdir "$s" -- "$py" -u "${args[@]}"
