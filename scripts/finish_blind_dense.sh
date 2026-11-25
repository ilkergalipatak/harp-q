#!/usr/bin/env bash
# Offline proof only. Do not run an additional GPU client while the timed panel is live.
set -euo pipefail
if (( $# != 10 )); then
  echo 'usage: finish_blind_dense.sh STUDY HARP_ROOT GGUF_ROOT DRIVER DENSE_LIB PILOT SCORER LIB_LOCK GPU_NATIVE_BUILD NEW_PROOF' >&2
  exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
py=${PYTHON:-python3}
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
umask 077
mkdir -- "${10}"
"$py" scripts/audit_blind_dense.py --harp "$2" --gguf "$3" --control "$4" --inputs "$1/inputs" \
    --ledger "$1/ledger" --out "${10}/timing.json"
sha=$(sha256sum "${10}/timing.json" | cut -d' ' -f1)
args=(--harp "$2" --inputs "$1/inputs" --timing "${10}/timing.json" --sha "$sha" --out "${10}/scores")
"$py" scripts/blind_dense_quality.py score "${args[@]}" --gguf "$3" --control "$4" --library "$5" \
    --pilot "$6" --scorer "$7" --lock "$8"
"$py" scripts/blind_dense_quality.py audit "${args[@]}" --report "${10}/quality.json"
sha256sum "${10}/timing.json" "${10}/quality.json"
make test smoke golden-check demo PYTHON="$py" >"${10}/cpu.log" 2>&1
grep -E '^Ran |^OK$' "${10}/cpu.log"
ctest --test-dir "$9" --output-on-failure >"${10}/native.log" 2>&1
grep -E 'tests passed|Total Test time' "${10}/native.log"
if grep -q 'Skipped' "${10}/native.log"; then echo 'unexpected skip on CUDA host' >&2; exit 1; fi
