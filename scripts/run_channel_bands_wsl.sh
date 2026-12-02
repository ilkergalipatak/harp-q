#!/usr/bin/env bash
set -euo pipefail
umask 077
phase=$1; r=$2; d=$3; s="$d/src"; py="$r/model-venv/bin/python"
b="$r/mistral-w2-first-v1"; a="$r/mistral-w4-activation-v1";pack="$r/mistral-anchor.XdKuDc/packs"
crc="$r/e6-clock.lqHZpI/libharpq_clock.so";ids="$r/mistral-ffn-floor-v1/inputs.i64";shared="$r/anchor-native.TVRyO7/shared"
out="$d/$phase";gib=4;srcs=("$s" "$r/model-venv" "$r/lib" "$crc" "$a/fit/manifest.json" "$b/bank/manifest.json" "$b/side/manifest.json" "$pack/manifest.json")
case "$phase" in
bundles)
    srcs+=("$d/bands" "$a/fit/diag"/*.mlp.up_proj.t1)
    args=(scripts/pack_channel_bundles.py "$a/fit" "$d/bands" "$out");;
physical|joint-op)
    srcs+=("$d/score/result.json" "$d/score/witness.npz" "$b/bank"/*.mlp.{up,down}_proj.g0 "$b/side"/*.mlp.down_proj.top)
    args=(scripts/replay_channel_bands.py "$b/bank" "$b/side" "$a/fit" "$d/bands" "$d/score" "$crc" "$out")
    if [[ $phase == joint-op ]]; then srcs+=("$d/bands/catalog.json" "$d/bundles");args+=(--joint "$d/bundles")
    else srcs+=("$d/bands" "$a/fit/diag"/*.mlp.up_proj.t1); fi;;
bands)
    srcs+=("$b/bank"/*.mlp.down_proj.{g0,t1,t2,t3})
    args=(scripts/pack_channel_bands.py "$b/bank" "$crc" "$out");;
storage-[abcd]|layout-[1-8]|history-[1-8])
    case "$phase" in storage-b|storage-c|layout-[3-6]|history-[3-6]) gib=2;; esac
    srcs+=("$d/physical/result.json" "$pack"/*.self_attn.*.{0,1,2,3} "$b/bank"/*.g0 "$a/fit/diag"/*.mlp.gate_proj.t1)
    args=(scripts/sweep_channel_bands.py "$pack" "$b/bank" "$a/fit" "$d/bands" "$d/physical/result.json" "$out/receipt.json" "$gib")
    case "$phase" in layout-[2367]|history-[2367]) srcs+=("$d/bundles");args+=(--joint "$d/bundles");;
        *) srcs+=("$d/bands" "$a/fit/diag"/*.mlp.up_proj.t1);; esac
    if [[ $phase == history-* ]]; then
        srcs+=("$d/trace/result.json" "$d/trace/witness.npz" "$d/bundles/catalog.json")
        args[0]=scripts/sweep_channel_histories.py
        args+=(--trace "$d/trace" --catalog "$d/bundles/catalog.json")
        case "$phase" in history-[5-8]) args+=(--reverse);; esac
    fi;;
score|dispersion|trace)
    srcs+=("$ids" "$shared" "$a/fit/diag"/*.mlp.{up,gate}_proj.t1 "$pack"/*.self_attn.*.{0,1,2,3}
           "$b/bank"/*.g0 "$b/bank"/*.mlp.down_proj.{t1,t2,t3} "$b/side"/*.mlp.down_proj.top)
    args=(scripts/score_channel_bands.py "$ids" "$pack" "$shared" "$crc" "$a/fit/manifest.json" "$out" "$b/bank" "$b/side")
    if [[ $phase != score ]]; then args+=(--"$phase"); fi;;
*) exit 2;;
esac
mkdir -m700 "$out" "$out/tmp"
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out/tmp"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8 CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --unshare-net)
for p in "${srcs[@]}"; do fs+=(--ro-bind "$p" "$p"); done
fs+=(--bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
systemd-run --user --quiet --scope -p MemoryMax="${gib}G" -p MemorySwapMax=0 -- bwrap "${fs[@]}" --chdir "$s" -- "$py" -u "${args[@]}"
