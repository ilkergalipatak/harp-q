#!/usr/bin/env bash
# Offline only. The frozen calibration root is read-only; reserve a new study directory.
set -euo pipefail
if (( $# != 9 )); then
  echo 'usage: bash scripts/w4_confirmation_pilot.sh MISTRAL_PILOT CAL_ROOT PRIOR_INPUTS TRAIN TEST LIB GGUF SCORE_EXE NEW_OUT' >&2
  exit 2
fi
pilot=$1;cal=$2;prior=$3;train=$4;test_data=$5;lib=$6;gguf=$7;exe=$8;out=$9
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
py=${PYTHON:-python3}
export PYTHONPATH="$repo/src:$repo/scripts" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
umask 077
mkdir -- "$out"
"$py" "$repo/scripts/freeze_w4_confirmation.py" --pilot "$pilot" --cal "$cal" --prior "$prior" \
  --train "$train" --test "$test_data" --out "$out/inputs"
for j in 0 1 2 3; do
  mkdir -- "$out/panel$j"
  for arm in w4 balanced native q4_k_m original; do
    "$py" "$repo/scripts/score_w4_confirmation.py" "$arm" --panel "$j" --pilot "$pilot" --cal "$cal" \
      --library "$lib" --gguf "$gguf" --exe "$exe" --inputs "$out/inputs" --out "$out/panel$j/$arm"
  done
done
"$py" "$repo/scripts/audit_w4_confirmation.py" --root "$out" --cal "$cal" --library "$lib" --out "$out/audit.json"
