#!/usr/bin/env bash
set -eCuo pipefail
dest=$(dirname "$(realpath "$0")")
export FROZEN_QUOTA="$1" OUT="$dest"
cd ..
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$FROZEN_QUOTA:$PWD:$PWD/..:$PYTHONPATH"
"$py" "$dest/mistral_token_rate_bound.py" > "$dest/bound.json"
"$py" "$dest/mistral_token_rate_bound.py" | cmp - "$dest/bound.json"
cat "$dest/bound.json"
