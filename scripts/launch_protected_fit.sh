#!/usr/bin/env bash
set -eCuo pipefail
# From the physical Mistral bank in its original parent environment.
export FROZEN_QUOTA="$1"
here=$(dirname "$(realpath "$0")")
export OUT="$here"  # Required by the older screen module at import time.
cd ..
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$FROZEN_QUOTA:$PWD:$PWD/..:$PYTHONPATH"
"$py" "$here/freeze_protected_fit.py"
