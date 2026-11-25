#!/usr/bin/env bash
# Offline, one first-block export; never mark a reduced control as a trained checkpoint.
set -euo pipefail
if (( $# != 6 )) || [[ $1 != fixture && $1 != pretrained ]]; then
  echo 'usage: expert_budget_block.sh fixture|pretrained METADATA FIRST_SHARD TRACE_LIBRARY DEMAND_LIBRARY NEW_OUTPUT' >&2
  exit 2
fi
kind=$1
metadata=$(realpath -e -- "$2"); shard=$(realpath -e -- "$3")
trace=$(realpath -e -- "$4"); lib=$(realpath -e -- "$5"); out=$(realpath -m -- "$6")
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
py=${PYTHON:-python3}
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(sha256sum "$lib" | cut -d' ' -f1)" = 472a8840360225dbacfe3879aba54f70c174a47db15ac210db06dff2c451582d
umask 077
mkdir -- "$out"
base="$out/baseline"; pkg="$base/package"
bash scripts/mixtral_block_pilot.sh "$kind" "$metadata" "$shard" "$trace" "$base" --traffic
# Seal only the new, privately owned export, *after* the fixed-prefix audit.
receipt=$(sha256sum "$pkg/receipt.json" | cut -d' ' -f1)
original=$(sha256sum "$base/original/report.json" | cut -d' ' -f1)
pin=$("$py" scripts/seal_moe_demand.py "$pkg" --receipt-sha "$receipt")
args=(--kind "$kind" --library "$lib" --package "$pkg" --pin "$pin" --receipt-sha "$receipt")
strace -f -qq -yy -s 0 --status=successful -e trace=pread64,read,readv,preadv,preadv2,mmap -o "$out/stream.strace" \
  "$py" scripts/run_expert_budget.py stream "${args[@]}" --out "$out/stream"
"$py" scripts/run_expert_budget.py oracle "${args[@]}" --out "$out/oracle"
"$py" scripts/audit_expert_budget.py "${args[@]}" --baseline "$base" --baseline-library "$trace" \
  --original "$base/original" --original-sha "$original" --out "$out"
sha256sum "$base/traffic.json" "$out/audit.json"
