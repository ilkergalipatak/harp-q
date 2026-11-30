#!/usr/bin/env bash
# Four fixed arms, eight independent 64-window chunks. No model download or fit.
set -euo pipefail
[[ $# == 9 ]] || { echo 'PARENT STUDY PANELS PRE_SCORE_SHA EXTERNAL ANCHOR LANG MODEL CRC' >&2; exit 2; }
r=$1; d=$2; inp=$3; seal=$4; ext=$5; anchor=$6; lang=$7; model=$8; crc=$9
py="$r/model-venv/bin/python"; src="$d/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$src/src:$src/scripts" LD_LIBRARY_PATH="$ext/llama-build/bin:$r/lib:/usr/lib/wsl/lib"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
cd "$d"
[[ "$seal" =~ ^[0-9a-f]{64}$ && $(sha256sum "$inp/seal.json" | cut -c1-64) == "$seal" ]]
[[ $(df -B1 --output=avail . | tail -1) -ge 6442450944 ]] || { echo 'Need 6 GiB free; no deletion.' >&2; exit 2; }
test ! -e panels && test ! -e receipts.sha256 && test ! -e quality.json || exit 2
mkdir -m 700 panels
cp -- "$inp/seal.json" "$inp/ids.npy" "$inp"/chunk-{0..7}.npy panels/
"$py" -c 'from pathlib import Path;import sys;from harpq.qconfirm import locked_panel;from harpq.integrity import sha256_file as h
p=Path("panels");r=locked_panel(p/"seal.json",sys.argv[1])
if h(p/"ids.npy")!=r["panel"] or [h(p/f"chunk-{i}.npy") for i in range(8)]!=r["chunks"]: raise ValueError("unsealed panel copy")' "$seal"
pins=(); files=()
for i in {0..7}; do
  for job in external micro; do
    "$py" "$src/scripts/launch_qlayer.py" "$job" "$r" "$d" "$d" "$lang" "$model" "$anchor/packs" "$crc" \
      --external "$ext" --chunk "$i" --second-seal "$seal"
    file="$job-$i/result.json"; files+=("$file"); pins+=("$(sha256sum "$file" | cut -c1-64)")
  done
done
(set -C; sha256sum "${files[@]}" >receipts.sha256)
(set -C; "$py" "$src/scripts/audit_qconfirm.py" "$d" "$lang" "$anchor" "${pins[@]}" \
  --second-seal "$seal" --raw >quality.json)
sha256sum receipts.sha256 quality.json
