#!/usr/bin/env bash
set -eCuo pipefail
here=$(dirname "$(realpath "$0")")
old=$(realpath "$1")
export PYTHONPATH="$here:$old/control:$old:$PWD/online-lease.5elRAF:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for arm in split seekable native; do sha256sum -c --quiet "$here/$arm-source.sha256"; done
"$py" "$here/audit_protected_generation.py" "$here" "$2" --split "$3" --seekable "$4" --native "$5" > "$here/summary.json"
sha256sum "$here/summary.json"
cat "$here/summary.json"
