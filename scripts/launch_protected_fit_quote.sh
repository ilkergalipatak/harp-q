#!/usr/bin/env bash
set -eCuo pipefail
here=$(dirname "$(realpath "$0")")
export PYTHONPATH="$here:$PWD/online-lease.5elRAF:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 19 "$py" "$here/quote_protected_fit_masks.py" "$1" "$2" "$3" > "$here/fit-wire.json"
sha256sum "$here/fit-wire.json"
