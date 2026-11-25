#!/usr/bin/env bash
# Offline, no timing claim: use the separately pinned fixture and its original BF16 dense reference.
set -euo pipefail
if (( $# != 4 )); then echo 'usage: expert_budget_fixture.sh SEALED_PACKAGE ORIGINAL_RUN LIB NEW_OUTPUT' >&2; exit 2; fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
py=${PYTHON:-python3}
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(sha256sum "$3" | cut -d' ' -f1)" = 472a8840360225dbacfe3879aba54f70c174a47db15ac210db06dff2c451582d
umask 077
mkdir -- "$4"
common=(--library "$3" --package "$1" --pin 9db65bdf28b58f1503a1ba55c784d622ac1e8499f4343f70bb5b9144097a3df7
        --receipt-sha ed05c9d39e714d2ee746e56d34ffa66daf80ee4c7e281d3503422cbd8b812e13)
strace -f -qq -yy -s 0 --status=successful -e trace=pread64,read,readv,preadv,preadv2,mmap -o "$4/stream.strace" \
    "$py" scripts/run_expert_budget.py stream --kind fixture "${common[@]}" --out "$4/stream"
"$py" scripts/run_expert_budget.py oracle --kind fixture "${common[@]}" --out "$4/oracle"
"$py" scripts/audit_expert_budget.py "${common[@]}" --original "$2" --out "$4" \
    --original-sha 41d750abefc3c385c38ae2e5cad90eab34485da861c7be548380e1f04bc7be8f
sha256sum "$4/audit.json"
