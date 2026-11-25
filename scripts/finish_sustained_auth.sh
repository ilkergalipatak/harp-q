#!/usr/bin/env bash
# One-shot, offline postprocessing after all timed processes have exited.
set -euo pipefail
if (( $# != 6 )); then
  echo 'usage: bash scripts/finish_sustained_auth.sh ROOT IDS DENSE_LIB PRIOR_WORKERS ORIGINAL_PILOT NEW_OUTPUT' >&2
  exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
py=${PYTHON:-python3}
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
clients=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if [[ -n $clients ]]; then echo 'GPU busy; do not overlap with timing' >&2; exit 1; fi
"$py" -c 'import json,sys;from pathlib import Path;from harpq.repaired_envelope import auth32_cases,auth32_name
for case in auth32_cases():
    root=Path(sys.argv[1])/auth32_name(*case)
    if json.loads((root/"scope.json").read_text())["rc"] or not (root/"logits.npy").is_file():
        raise ValueError(f"incomplete run: {root}")' "$1"
umask 077
mkdir -- "$6"
"$py" scripts/replay_repaired_envelope.py auth32 --root "$1" --ids "$2" --library "$3" --out "$6/dense"
"$py" scripts/audit_sustained_auth.py --root "$1" --ids "$2" --prior "$4" --oracle "$6/dense" --out "$6/measured.json"
args=(--root "$1" --ids "$2" --experiment "$6/measured.json" --library "$3" --out "$6/original")
"$py" scripts/original_auth32.py score "${args[@]}" --pilot "$5"
"$py" scripts/original_auth32.py audit "${args[@]}" --report "$6/quality.json"
sha256sum "$6/measured.json" "$6/quality.json"
