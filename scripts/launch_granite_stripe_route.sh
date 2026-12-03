#!/usr/bin/env bash
# Fresh sibling of rtn-wire-v1; screen and replay can be run separately.
set -eCuo pipefail
out=$(realpath "${2:-$(dirname "$0")}"); study=$(dirname "$out"); root=$(dirname "$(dirname "$study")")
py="$root/model-venv/bin/python"
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$out/src:$study/last-language.BmboXQ/code/scripts"
cd "$out"
case "$1" in
screen) "$py" granite_stripe_route_screen.py "$study" "$out";;
live)
  read -r idx points choices < <(python3 -c 'import json;p=json.load(open("screen.json"))["pins"];print(p["index.bin"],p["points.json"],p["choices.bin"])')
  for arm in A B C; do
    systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" granite_stripe_route_live.py "$study/rtn-wire-v1/pack" "$out" "$arm" "$idx" "$points" "$choices"
  done;;
*) exit 2;;
esac
