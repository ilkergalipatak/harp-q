#!/usr/bin/env bash
set -euo pipefail
umask 077
r=$1;d=$2;g=$3;cache=$4
[[ $g == 2 || $g == 4 ]] && [[ $cache == 0 || $cache == 1 ]] || exit 2
label=${5:-live}
args=();extra=()
case "$label" in
  live|repeat|control-a|control-b|serial-a|serial-b) ;;
  join-stock-[ab]|join-ready-[ab])
    [[ $g == 4 && $cache == 1 ]] || exit 2
    args+=(--parent-dma overlap --frame-auth "$d/v4-frame-auth.so" --workers 4)
    extra+=("$d/v4-frame-auth.so")
    if [[ $label == join-ready-* ]];then
      extra+=("$d/completion-replay-v1/ready.so");args+=(--completion-ring "$d/completion-replay-v1/ready.so")
    else extra+=("$d/v4-role-ring.so");args+=(--role-ring "$d/v4-role-ring.so");fi;;
  service-plain|service-probe)
    [[ $g == 4 && $cache == 1 ]] || exit 2
    extra+=("$d/v4-role-ring.so" "$d/v4-frame-auth.so")
    args+=(--role-ring "$d/v4-role-ring.so" --parent-dma overlap --frame-auth "$d/v4-frame-auth.so" --workers 4)
    if [[ $label == service-probe ]];then args+=(--service-profile);fi;;
  profile-a|profile-b) args+=(--profile);;
  queue-profile-a|queue-profile-b) extra+=("$d/v4-role-ring.so");args+=(--role-ring "$d/v4-role-ring.so" --profile);;
  dma-blocking-[ab]|dma-ordered-[ab]|dma-overlap-[ab]|dma-witness-a)
    mode=${label#dma-};extra+=("$d/v4-role-ring.so");args+=(--role-ring "$d/v4-role-ring.so" --parent-dma "${mode%-*}");;
  auth-[14]-[ab]|auth-p-[ab])
    mode=${label#auth-};extra+=("$d/v4-role-ring.so");args+=(--role-ring "$d/v4-role-ring.so" --parent-dma overlap)
    if [[ ${mode%-*} != p ]];then extra+=("$d/v4-frame-auth.so");args+=(--frame-auth "$d/v4-frame-auth.so" --workers "${mode%-*}");fi;;
  ring-a|ring-b|board-a|board-b) extra+=("$d/v4-role-ring.so");args+=(--role-ring "$d/v4-role-ring.so");;
  *) exit 2;;
esac
s="$d/src"; out="$d/reuse-$label-$g-$cache";ids="$d/reuse-ids.i64";row=${6:-0}
case "$row" in
  0) ;;
  16|48) ids="$d/reuse-row$row.i64";out="$d/history-r$row-$label-$g-$cache";args+=(--history-row "$row");;
  *) exit 2;;
esac
virt="$out/gates"
v="$r/mistral-v4-prefix-v1/bank";l="$r/mistral-learned-bands-v1";b="$r/mistral-w2-first-v1";f="$r/mistral-w4-activation-v1/fit"
crc="$r/e6-clock.lqHZpI/libharpq_clock.so";pack="$r/mistral-anchor.XdKuDc/packs";shared="$r/anchor-native.TVRyO7/shared"
att="$r/qcompact.V3blrA/build/native/cuda/libharpq_anchor_fused.so";b1="$b/native/native/cuda/libharpq_w2_first.so"
ix="$r/qlayer.cxf0UF/rows.sha";host="$d/gate-host-s1/gate.so";kernel="$d/reuse-role-build/native/native/cuda/libharpq_v4_role.so"
mkdir -m700 "$out" "$out/data" "$out/tmp"
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export TMPDIR="$out/tmp" OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8
export CUBLAS_WORKSPACE_CONFIG=:4096:8 LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --tmpfs /mnt/c --unshare-net)
for path in "$s" "$r/model-venv" "$r/lib" /mnt/c/Windows/System32/nvidia-smi.exe "$crc" "$pack/manifest.json" \
  "$pack"/*.self_attn.*.{0,1,2} "$shared" "$ix" "$att" "$b1" "$host" "$kernel" "$f/manifest.json" \
  "$v" "$l/fit/manifest.json" "$l/fit"/*.coact "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top \
  "$ids" "$d/reuse-hot.bool" "${extra[@]}";do fs+=(--ro-bind "$path" "$path");done
for p in "$b/bank/manifest.json" "$b/bank"/*.mlp.gate_proj.g0 "$f/diag"/*.mlp.gate_proj.t1; do fs+=(--ro-bind "$p" "$virt/${p##*/}");done
fs+=(--bind "$out/data" "$out/data" --bind "$out/tmp" "$out/tmp" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
systemd-run --user --quiet --scope -p MemoryMax="${g}G" -p MemorySwapMax=0 -- bwrap "${fs[@]}" \
  --chdir "$s" -- "$r/model-venv/bin/python" -u scripts/live_v4_reuse.py "$ids" "$d/reuse-hot.bool" \
  "$pack" "$v" "$virt" "$f/manifest.json" "$l/fit" "$b/side" "$shared" "$ix" "$att" "$b1" "$host" "$kernel" "$crc" "$out/data" "$g" "$cache" "${args[@]}"
