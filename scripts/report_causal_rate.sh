#!/usr/bin/env bash
set -eCuo pipefail
export OUT FROZEN_QUOTA="$1"
OUT=$(dirname "$(realpath "$0")")
cd ..
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$OUT:$FROZEN_QUOTA:$PWD:$PWD/..:$PYTHONPATH"
"$py" "$OUT/explain_causal_rate.py" > "$OUT/parity-audit.json"
"$py" "$OUT/explain_causal_rate.py" | cmp - "$OUT/parity-audit.json"
cat "$OUT/parity-audit.json"
