#!/usr/bin/env bash
# From the validated physical bank. No dataset, tokenizer or panel discovery.
set -eCuo pipefail
umask 077
w=$(realpath "$1"); d=$(realpath "$2"); root=$(realpath "$d/../.."); a=$(realpath ..)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$w/code:$d/normalized-input:$d:$d/..:$a:$a/..:$PYTHONPATH"
cd "$w"
test ! -e receipt.json; test ! -e run.log
echo "$3  source.sha256" | sha256sum -c -
(cd code && sha256sum -c --quiet ../source.sha256)
"$py" -c 'from pathlib import Path; import protected_rate,score_odd_swap_probe; assert Path(protected_rate.__file__).resolve()==Path("code/protected_rate.py").resolve()'
systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" -u code/score_odd_swap_probe.py "$root" "$d/normalized-input/fit" "$a/../census.json" "$w" >run.log 2>&1
"$py" code/report_odd_swap_probe.py "$w"
