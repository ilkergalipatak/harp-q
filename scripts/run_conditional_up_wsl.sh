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
aliases=()
case "$phase" in
gram-bank) files+=("$model"/model-0000{1,2}-of-00002.safetensors "$v/table.page" "$v/catalog.json" "$d/gram-fit/result.json" "$d/gram-fit"/*.gram)
    args=(scripts/pack_rotated_up.py "$model" "$l/fit" "$v" "$crc" "$out" --grams "$d/gram-fit" --fit-pin "$4");;
rotated-bank) files+=("$model"/model-0000{1,2}-of-00002.safetensors "$v/table.page" "$v/catalog.json")
    args=(scripts/pack_rotated_up.py "$model" "$l/fit" "$v" "$crc" "$out");;
w2-bank) files+=("$model"/model-0000{1,2}-of-00002.safetensors "$v/table.page")
    args=(scripts/pack_v4_bank.py "$model" "$l/fit" "$v/table.page" "$crc" "$out" --trellis);;
w2-screen) files+=("$model"/model-0000{1,2}-of-00002.safetensors "$v/table.page" "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top)
    args=(scripts/screen_w2_trellis.py "$model" "$l/fit" "$b/side" "$v/table.page" "$out");;
sub-pack) files+=("$v/catalog.json" "$v"/*.joint);args=(scripts/pack_subband32.py "$v" "$crc" "$out");;
split-direct|split-faults|split-missing|sub-direct|sub-faults|sub-missing)
    proof="$d/${phase%-*}-proof";files+=("$v/catalog.json" "$v/table.page" "$v"/*.g0 "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top
            "$proof/result.json" "$proof/witness.npz")
    args=(scripts/replay_split_purchase.py "$v" "$l/fit" "$b/side" "$proof" "$crc" "$out" "$4")
    if [[ $phase == sub-* ]];then origin="$d/sub-pack";suffix=sub;files+=("$origin");args+=(--sub "$origin")
    else origin="$v";suffix=joint;files+=("$v"/*.joint);fi
    if [[ $phase == *-faults ]];then
        aliases+=(--ro-bind "$origin/L01.$suffix" "$d/fault-view/L00.$suffix" --ro-bind "$origin/L18.$suffix" "$d/fault-view/L17.$suffix")
        args+=(--fault-view "$d/fault-view")
    elif [[ $phase == *-missing ]];then args+=(--missing --fault-view "$d/not-mounted");fi;;
q4|split-q4|sub-q4|regret-q4) ex="$r/mistral-external-history-v1";libs="$r/anchor-allocate.LRK8uR/llama-build/bin"
    ids="$d/panel/inputs.i64";if [[ $phase == sub-q4 ]];then ids="$d/panel-d/inputs.i64";fi
    if [[ $phase == regret-q4 ]];then ids="$r/mistral-conditional-up-v1/panel/inputs.i64";fi
    files=("$s" "$r/lib" "$r/model-venv" /mnt/c/Windows/System32/nvidia-smi.exe "$ids" "$ex/toolchain.sha256"
           "$ex/control" "$ex/private/q4.gguf" "$libs")
    opt=--conditional-replica;if [[ $phase == split-q4 ]];then opt=--split-c;fi
    if [[ $phase == sub-q4 ]];then opt=--sub-d;fi
    if [[ $phase == regret-q4 ]];then opt=--regret-a;fi
    args=(scripts/learned_gate_external.py "$ids" "$ex/toolchain.sha256" "$ex/control" "$ex/private/q4.gguf" "$out" "$opt");;
fit) files+=("$model"/model-0000{1,2}-of-00002.safetensors "$v/catalog.json" "$v/table.page" "$v"/*.mlp.up_proj.g0 "$v"/*.joint)
    args=(scripts/fit_conditional_up.py "$model" "$v" "$l/fit" "$crc" "$out");;
cold-up|balance-fit|affine-screen|v4|conditional|scalar|coverage|split-screen|split-confirm|split-proof|reuse-screen|reuse-confirm|reuse-gold|temperature-screen|temperature-confirm|gram-fit|gram-screen|gram-confirm|strata-screen|depth-screen|upshift-screen|upshift-confirm|unpaid-scale-fit|unpaid-subspace-fit|feedback-fit|feedback-tile-fit|schur-verify|schur-bank|schur-screen|schur-confirm|map-fit|map-pair-fit|map-pair-hold|map-hold|map-screen|map-confirm|unpaid-bank|unpaid-screen|unpaid-confirm|bonus-screen|bonus-confirm|sub-screen|sub-confirm|sub-proof|regret-screen|trellis-screen|roles-screen|down-errors-screen|add-screen|remove-screen|codec-fit|codec-map-screen|transfer-screen|upstream-screen|correction-fit|correction-screen|correction-missing|correction-geometry-screen|gain-fit|gain-screen|rotated-screen)
    ids="$d/panel/inputs.i64"
    if [[ $phase == *-screen || $phase == correction-missing ]];then ids="$r/mistral-conditional-up-v1/panel/inputs.i64";fi
    if [[ $phase == cold-up || $phase == balance-fit || $phase == codec-fit || $phase == correction-fit || $phase == gain-fit || $phase == gram-fit || $phase == unpaid-scale-fit || $phase == unpaid-bank || $phase == unpaid-subspace-fit || $phase == feedback-fit || $phase == feedback-tile-fit || $phase == schur-verify || $phase == schur-bank ]];then ids="$d/block-fit-inputs.i64";fi
    if [[ $phase == sub-confirm || $phase == sub-proof ]];then ids="$d/panel-d/inputs.i64";fi
    if [[ $phase == reuse-confirm || $phase == reuse-gold || $phase == bonus-confirm || $phase == temperature-confirm || $phase == gram-confirm || $phase == unpaid-confirm || $phase == upshift-confirm || $phase == schur-confirm || $phase == map-confirm ]];then ids="$r/mistral-split-purchase-v1/panel/inputs.i64";fi
    if [[ $phase == map-fit || $phase == map-pair-fit ]];then ids="$d/schur-first.i64";elif [[ $phase == map-hold || $phase == map-pair-hold ]];then ids="$d/schur-last.i64";fi
    files+=("$ids" "$shared" "$pack/manifest.json" "$pack"/*.self_attn.*.{0,1,2} "$b/bank/manifest.json"
            "$b/bank"/*.mlp.gate_proj.g0 "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top "$a/fit/manifest.json"
            "$a/fit/diag"/*.mlp.gate_proj.t1)
    if [[ $phase == scalar ]];then
        files+=("$l/bank" "$l/fit"/*.freq "$b/bank"/*.mlp.{up,down}_proj.g0 "$b/bank"/*.mlp.down_proj.{t1,t2,t3} "$a/fit/diag"/*.mlp.up_proj.t1)
    elif [[ $phase == trellis-screen ]];then v="$d/w2-bank";files+=("$v")
    elif [[ $phase == sub-* ]];then files+=("$d/sub-pack" "$v/catalog.json" "$v/table.page" "$v"/*.g0)
    else files+=("$v");fi
    common=("$ids" "$pack" "$shared" "$crc" "$a/fit/manifest.json" "$out" "$b/bank" "$b/side" "$l/fit" "$v")
    if [[ $phase == cold-up ]];then
        args=(scripts/score_cold_up.py "${common[@]}")
    elif [[ $phase == balance-fit ]];then
        files+=("$model"/model-0000{1,2}-of-00002.safetensors)
        args=(scripts/screen_up_balance.py "${common[@]}" "$model")
    elif [[ $phase == affine-screen ]];then
        files+=("$d/q4-affine-bank-v1/catalog.json" "$d/q4-affine-bank-v1"/*.g0 "$d/q4-affine-bank-v1"/*.up)
        args=(scripts/score_q4_affine.py "${common[@]}" "$d/q4-affine-bank-v1" "$4")
    elif [[ $phase == schur-screen || $phase == schur-confirm || $phase == map-* ]];then
        files+=("$d/schur-bank/catalog.json" "$d/schur-bank"/*.g0 "$d/schur-bank"/*.up)
        args=(scripts/score_rotated_up.py "${common[@]}" "$d/schur-bank" "$4" --schur "$phase")
        if [[ $phase == map-hold || $phase == map-pair-hold || $phase == map-screen || $phase == map-confirm ]];then args+=(--bits "$5");fi
    elif [[ $phase == schur-verify || $phase == schur-bank ]];then
        files+=("$model"/model-0000{1,2}-of-00002.safetensors)
        args=(scripts/pack_v4_schur.py "${common[@]}" "$model");if [[ $phase == schur-bank ]];then args+=(--bank);fi
    elif [[ $phase == feedback-fit || $phase == feedback-tile-fit ]];then
        files+=("$model"/model-0000{1,2}-of-00002.safetensors)
        args=(scripts/screen_v4_feedback.py "${common[@]}" "$model")
        if [[ $phase == feedback-tile-fit ]];then args+=(--tiles);fi
    elif [[ $phase == upshift-screen || $phase == upshift-confirm ]];then
        args=(scripts/score_up_transfer.py "${common[@]}" "$phase")
    elif [[ $phase == unpaid-subspace-fit ]];then
        files+=("$model"/model-0000{1,2}-of-00002.safetensors)
        args=(scripts/fit_unpaid_subspace.py "${common[@]}" "$model")
    elif [[ $phase == unpaid-bank ]];then
        files+=("$model"/model-0000{1,2}-of-00002.safetensors)
        args=(scripts/pack_unpaid_scale.py "${common[@]}" "$model")
    elif [[ $phase == unpaid-screen || $phase == unpaid-confirm ]];then
        files+=("$d/unpaid-bank/catalog.json" "$d/unpaid-bank"/*.g0 "$d/unpaid-bank"/*.up)
        args=(scripts/score_rotated_up.py "${common[@]}" "$d/unpaid-bank" "$4" --unpaid "$phase")
    elif [[ $phase == unpaid-scale-fit ]];then
        files+=("$model"/model-0000{1,2}-of-00002.safetensors)
        args=(scripts/collect_unpaid_scale.py "${common[@]}" "$model")
    elif [[ $phase == strata-screen || $phase == depth-screen ]];then
        files+=("$model"/model-0000{1,2}-of-00002.safetensors)
        args=(scripts/score_v4_role_strata.py "${common[@]}" "$model")
        if [[ $phase == depth-screen ]];then args+=(--depth);fi
    elif [[ $phase == gram-fit ]];then
        args=(scripts/fit_v4_gram_up.py "${common[@]}")
    elif [[ $phase == gram-screen || $phase == gram-confirm ]];then
        files+=("$d/gram-bank/catalog.json" "$d/gram-bank"/*.g0 "$d/gram-bank"/*.up)
        args=(scripts/score_rotated_up.py "${common[@]}" "$d/gram-bank" "$4" --gram "$phase")
    elif [[ $phase == rotated-screen ]];then
        files+=("$d/rotated-bank/rotation.page" "$d/rotated-bank/catalog.json" "$d/rotated-bank"/*.g0 "$d/rotated-bank"/*.up)
        args=(scripts/score_rotated_up.py "${common[@]}" "$d/rotated-bank" "$4")
    elif [[ $phase == gain-fit || $phase == gain-screen ]];then
        args=(scripts/score_causal_gain.py "${common[@]}")
        if [[ $phase == gain-screen ]];then files+=("$d/gain.page");args+=(--page "$d/gain.page" --page-pin "$4");fi
    elif [[ $phase == correction-fit ]];then
        files+=("$model"/model-0000{1,2}-of-00002.safetensors);args=(scripts/score_paired_correction.py "${common[@]}" --model "$model")
    elif [[ $phase == correction-screen || $phase == correction-missing || $phase == correction-geometry-screen ]];then
        files+=("$d/correction-fit/catalog.json")
        if [[ $phase != correction-missing ]];then files+=("$d/correction-fit"/*.hqc);fi
        args=(scripts/score_paired_correction.py "${common[@]}" --records "$d/correction-fit" --pin "$4")
        if [[ $phase == correction-geometry-screen ]];then
            files+=("$model"/model-0000{1,2}-of-00002.safetensors);args+=(--inspect-model "$model")
        fi
    elif [[ $phase == upstream-screen ]];then
        files+=("$model"/model-0000{1,2}-of-00002.safetensors);args=(scripts/score_upstream_cross.py "${common[@]}" "$model")
    elif [[ $phase == transfer-screen ]];then
        files+=("$model"/model-0000{1,2}-of-00002.safetensors);args=(scripts/score_down_transfer.py "${common[@]}" "$model")
    elif [[ $phase == codec-fit || $phase == codec-map-screen ]];then
        files+=("$d/w2-bank");args=(scripts/score_block_codec_fit.py "${common[@]}" "$d/w2-bank" "$4")
        if [[ $phase == codec-map-screen ]];then args+=(--mask "$5");fi
    elif [[ $phase == add-screen || $phase == remove-screen ]];then
        files+=("$d/w2-bank");args=(scripts/score_down_sensitivity.py "${common[@]}" "$d/w2-bank" "$4" "${phase%-screen}")
    elif [[ $phase == down-errors-screen ]];then
        files+=("$d/w2-bank" "$model"/model-0000{1,2}-of-00002.safetensors)
        args=(scripts/measure_down_geometry.py "${common[@]}" "$d/w2-bank" "$model" "$4")
    elif [[ $phase == roles-screen ]];then
        files+=("$d/w2-bank");args=(scripts/score_trellis_roles.py "${common[@]}" "$d/w2-bank" "$4")
    elif [[ $phase == trellis-screen ]];then
        args=(scripts/score_trellis_cal.py "${common[@]}" "$4")
    elif [[ $phase == regret-screen ]];then
        args=(scripts/score_refinement_regret.py "${common[@]}")
    elif [[ $phase == sub-* ]];then
        args=(scripts/score_subband32.py "${common[@]}" "$d/sub-pack" "$4" "$phase")
        if [[ $phase != sub-screen ]];then args+=(--choice "$5");fi
    elif [[ $phase == bonus-* ]];then
        files+=("$d/reuse-hot.bool");args=(scripts/score_v4_bonus.py "${common[@]}" "$d/reuse-hot.bool" "$phase")
    elif [[ $phase == temperature-* ]];then
        args=(scripts/score_split_purchase.py "${common[@]}" "reuse-${phase#temperature-}" --choice down60-twopass --export-logits)
    elif [[ $phase == reuse-* ]];then
        args=(scripts/score_split_purchase.py "${common[@]}" "$phase" --choice down60-twopass)
    elif [[ $phase == split-* ]];then
        args=(scripts/score_split_purchase.py "${common[@]}" "$phase")
        if [[ $phase != split-screen ]];then args+=(--choice "$4");fi
    else args=(scripts/score_conditional_up.py "${common[@]}" "$l/bank" "$phase" "$4");fi
    if [[ $phase == conditional ]];then files+=("$d/fit/up.table");args+=(--table "$d/fit/up.table" --table-pin "$5");fi;;
*) exit 2;;
esac
mkdir -m700 "$out" "$out/tmp"
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out/tmp" CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export CUBLAS_WORKSPACE_CONFIG=:4096:8 LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
if [[ $phase == *q4 ]];then export LD_LIBRARY_PATH="$libs:$LD_LIBRARY_PATH";fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --tmpfs /mnt/c --unshare-net)
for f in "${files[@]}";do fs+=(--ro-bind "$f" "$f");done
fs+=("${aliases[@]}" --bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
mem=(-p MemoryMax=4G -p MemorySwapMax=0)
# Start reclaim before the hard wall: WSL can briefly charge >memory.max
# while faulting the Q4 mmap. Keep the same strict admission test on peak.
if [[ $phase == *q4 ]];then mem+=(-p MemoryHigh=3584M);fi
systemd-run --user --quiet --scope "${mem[@]}" -- bwrap "${fs[@]}" --chdir "$s" -- "$py" -u "${args[@]}"
