#!/usr/bin/env bash
# Start in archived physical bank; use an empty private workspace and pinned offline environment.
set -eCuo pipefail
umask 077
w=$(realpath "$1"); draw=$(realpath "$2"); old=$(realpath "$3"); second=$(realpath "$4")
rule=$5; gpu=$6; fit="$draw/normalized-input/fit"; archive=$(realpath ..)
export CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$w/code:$draw/normalized-input:$draw:$draw/..:$archive:$archive/..:$PYTHONPATH"
cd "$w"
echo "$rule  source.sha256" | sha256sum -c -
(cd code && sha256sum -c --quiet ../source.sha256)
test ! -e panel; test ! -e fixed; test ! -e hybrid
"$py" -c 'import score_hybrid_language; import audit_hybrid_language; from harpq.mixtral_wsl import check_idle; import os; print(check_idle(os.environ["CUDA_VISIBLE_DEVICES"]))'
"$py" -u code/freeze_protected_documents.py "$draw/.." --previous-panel "$old/panel" --second-panel "$second/panel" --validation "$old/validation-00000-of-00001.parquet" --rule-pin "$rule" --out panel > draw.json
seal=$("$py" -c 'import json;print(json.load(open("draw.json"))["seal"])')
echo "$seal  panel/seal.json" | sha256sum -c -
scope=(systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" -u)
for arm in fixed hybrid; do
    mkdir "$arm"
    "${scope[@]}" code/score_hybrid_language.py "$w" "$fit" "$archive/../census.json" "$arm" "$rule" "$seal" > "$arm/run.log" 2>&1
done
"$py" -u code/audit_hybrid_language.py "$w" "$fit" "$rule" "$seal"
