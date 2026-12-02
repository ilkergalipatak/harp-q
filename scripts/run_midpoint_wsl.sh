#!/usr/bin/env bash
# Only the pinned 16-row slice enters each calibration worker; no labels/other corpus.
set -euo pipefail
umask 077
phase=$1;r=$2;d=$3;s="$d/src";py="$r/model-venv/bin/python";out="$d/$phase"
b="$r/mistral-w2-first-v1";a="$r/mistral-w4-activation-v1";l="$r/mistral-learned-bands-v1"
pack="$r/mistral-anchor.XdKuDc/packs";crc="$r/e6-clock.lqHZpI/libharpq_clock.so";shared="$r/anchor-native.TVRyO7/shared"
PYTHONPATH="$s/src:$s/scripts";export PYTHONPATH
if [[ $phase == prepare ]];then
    "$py" -c 'import sys,numpy as np;from pathlib import Path;from io import BytesIO;from hashlib import sha256
from harpq.lazy_experts import bound_bytes
from harpq.w4_activation import FIT
from harpq.midpoint_base import TRAIN,SELECT
x=np.load(BytesIO(bound_bytes(Path(sys.argv[1]),FIT,65536)),allow_pickle=False);assert x.shape==(32,65)
for j,(name,pin) in enumerate((("train",TRAIN),("select",SELECT))):
    raw=x[16*j:16*(j+1),:64].astype("<i8").tobytes();assert sha256(raw).hexdigest()==pin
    with (Path(sys.argv[2])/(name+".i64")).open("xb") as f:f.write(raw)' "$a/panel/fit.npy" "$d"
    exit
fi
files=("$s" "$r/lib" "$r/model-venv" "$crc" "$shared" "$pack/manifest.json" "$pack"/*.self_attn.*.{0,1,2}
       "$b/bank/manifest.json" "$b/bank"/*.g0 "$b/bank"/*.mlp.down_proj.{t1,t2,t3}
       "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top "$a/fit/manifest.json" "$a/fit/diag"/*.mlp.{up,gate}_proj.t1
       "$l/bank" "$l/fit/manifest.json" "$l/fit"/*.coact "$l/fit"/*.freq /mnt/c/Windows/System32/nvidia-smi.exe)
case "$phase" in
fit) file="$d/train.i64";worker=fit_midpoint_base.py;opts=();;
select|dev|gate|screen|compose|compose-dev|compose-gate)
    case $phase in select|compose) file="$d/select.i64";; screen) file="$d/train.i64";; *dev) file="$r/mistral-ffn-floor-v1/inputs.i64";; *gate) file="$l/check-inputs.i64";; esac
    worker=score_midpoint_base.py;opts=("$d/fit" "$4" "$phase" "${5:-both}");files+=("$d/fit/result.json")
    if [[ $phase == compose* ]];then opts+=(--groups "${@:6}");fi
    for arm in half full;do if [[ ${5:-both} == both || ${5:-both} == "$arm" ]];then files+=("$d/fit/$arm");fi;done;;
*) exit 2;;
esac
files+=("$file");mkdir -m700 "$out" "$out/tmp"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out/tmp" CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export CUBLAS_WORKSPACE_CONFIG=:4096:8 LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --tmpfs /mnt/c --unshare-net)
for f in "${files[@]}";do fs+=(--ro-bind "$f" "$f");done
fs+=(--bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- bwrap "${fs[@]}" --chdir "$s" -- "$py" -u "scripts/$worker" "$file" "$pack" "$shared" "$crc" "$a/fit/manifest.json" "$out" "$b/bank" "$b/side" "$l/fit" "$l/bank" "${opts[@]}"
