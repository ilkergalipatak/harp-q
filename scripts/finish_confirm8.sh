#!/usr/bin/env bash
# Untimed postprocessing. Run only after the sixteen cold workers have exited.
set -euo pipefail
if (( $# != 7 )); then
  echo 'usage: PYTHON=... bash finish_confirm8.sh BUDGET_ROOT IDS AUTH32_PROOF PANEL_JSON DENSE_LIB ORIGINAL_PILOT NEW_OUTPUT' >&2
  exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
py=${PYTHON:-python3}
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
umask 077
mkdir -- "$7"
common=(--root "$1" --ids "$2" --proof "$3")
"$py" scripts/audit_history_verify32.py "${common[@]}" --out "$7/previous.json"
test "$(sha256sum "$7/previous.json" | cut -d' ' -f1)" = b611bbd550352501cd9682550f24a15658ad4fd7e604a44b9480a6928a1d6e8e
"$py" scripts/audit_confirm8.py "${common[@]}" --panel "$4" --out "$7/measured.json"
h=$(sha256sum "$7/measured.json" | cut -d' ' -f1)
args=(--root "$1" --ids "$2" --measured "$7/measured.json" --measured-sha "$h" --out "$7/references")
"$py" scripts/confirm8_quality.py score "${args[@]}" --library "$5" --pilot "$6"
"$py" scripts/confirm8_quality.py audit "${args[@]}" --report "$7/quality.json"
sha256sum "$7/measured.json" "$7/quality.json"
