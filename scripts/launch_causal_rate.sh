#!/usr/bin/env bash
set -eCuo pipefail
export OUT FROZEN_QUOTA="$1"
OUT=$(dirname "$(realpath "$0")")
cd ..
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$OUT:$FROZEN_QUOTA:$PWD:$PWD/..:$PYTHONPATH"
"$py" "$OUT/screen_causal_rate.py" predict > "$OUT/predict.json"
pin=$(sha256sum "$OUT/predict.json" | cut -d' ' -f1)
"$py" "$OUT/screen_causal_rate.py" audit "$pin" > "$OUT/causal-report.json"
"$py" "$OUT/screen_causal_rate.py" audit "$pin" | cmp - "$OUT/causal-report.json"
cat "$OUT/causal-report.json"
