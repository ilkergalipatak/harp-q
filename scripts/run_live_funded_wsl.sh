#!/usr/bin/env bash
# W6/23 live worker cannot see future token IDs, weights, scores, or route witnesses.
set -euo pipefail
umask 077
r=$1;d=$2;row=$3;gib=$4;run=$5
[[ $row == 0 || $row == 32 ]] && [[ $gib == 2 || $gib == 4 ]] && [[ $run =~ ^[a-z0-9-]+$ ]] || exit 2
s="$d/src";py="$r/model-venv/bin/python";out="$d/$run";virt="$d/parents"
b="$r/mistral-w2-first-v1";a="$r/mistral-w4-activation-v1";l="$r/mistral-learned-bands-v1"
pack="$r/mistral-anchor.XdKuDc/packs";crc="$r/e6-clock.lqHZpI/libharpq_clock.so";shared="$r/anchor-native.TVRyO7/shared"
index="$r/qlayer.cxf0UF/rows.sha";att="$r/qcompact.V3blrA/build/native/cuda/libharpq_anchor_fused.so"
b1="$b/native/native/cuda/libharpq_w2_first.so";kernel="$d/native/native/cuda/libharpq_funded_live.so"
prompt="$d/prompt-$row.i64"
pin=2cc5f30c2160320c46503dfaaf17386008a795b32b36cb0337821a531307dc03
if [[ ${6:-original} == wide || ${6:-original} == proof ]]; then
    kernel="$d/native/native/cuda/libharpq_wide_live.so"
    pin=f4446ae331dc359ca7971343829c4e18bf76d39975a4e41d127c4e70dad51e63
fi
if [[ ${6:-original} == gatecpu || ${6:-original} == gategpu ]]; then
    kernel="$r/mistral-wide-live-v1/native/native/cuda/libharpq_wide_live.so"
    pin=f4446ae331dc359ca7971343829c4e18bf76d39975a4e41d127c4e70dad51e63
    prompt="$r/mistral-wide-live-v1/prompt-$row.i64"
    host_kernel="$d/gate-host-s1/gate.so"
    export OMP_PROC_BIND=spread OMP_PLACES=cores OMP_DYNAMIC=false
fi
mkdir -m700 "$out" "$out/tmp"
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out/tmp"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8 CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
files=("$s" "$r/lib" "$r/model-venv" "$crc" "$shared" "$index" "$att" "$b1" "$kernel" "$prompt"
    "$pack/manifest.json" "$pack"/*.self_attn.*.{0,1,2} "$l/bank/catalog.json" "$l/bank"/*.joint
    "$l/fit/manifest.json" "$l/fit"/*.coact "$a/fit/manifest.json" "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top)
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --tmpfs /mnt/c --unshare-net)
sm=/mnt/c/Windows/System32/nvidia-smi.exe
fs+=(--ro-bind "$sm" "$sm")
if [[ -n ${host_kernel:-} ]]; then fs+=(--ro-bind "$host_kernel" "$host_kernel"); fi
for f in "${files[@]}";do fs+=(--ro-bind "$f" "$f");done
for f in "$b/bank/manifest.json" "$b/bank"/*.mlp.gate_proj.g0 "$a/fit/diag"/*.mlp.gate_proj.t1 "$l/bank"/*.g0;do
    fs+=(--ro-bind "$f" "$virt/${f##*/}")
done
fs+=(--bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
args=("$prompt" "$pack" "$virt" "$a/fit/manifest.json" "$l/bank" "$l/fit" "$b/side"
      "$shared" "$index" "$crc" "$att" "$b1" "$kernel" "$out" "$pin" "$row" "$gib")
case "${6:-original}" in original);; clock) args+=(--clock);; plain) args+=(--new-tokens 12);;
    ahead) args+=(--new-tokens 12 --down-ahead);; wide) args+=(--new-tokens 12 --wide);;
    proof) args+=(--new-tokens 12 --wide --proof);;
    gatecpu|gategpu) args+=(--new-tokens 12 --wide --gate-arm "${6#gate}" --host-kernel "$host_kernel");;
    *) exit 2;; esac
systemd-run --user --quiet --scope -p MemoryMax="${gib}G" -p MemorySwapMax=0 -- bwrap "${fs[@]}" --chdir "$s" -- "$py" -u scripts/live_funded_mistral.py "${args[@]}"
