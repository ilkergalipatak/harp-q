#!/usr/bin/env bash
# No network. Use only a supplied first shard and reserve a new experiment directory.
set -euo pipefail
if [[ $# != 5 || ( $1 != pretrained && $1 != fixture ) ]]; then
  echo "usage: bash scripts/mixtral_block_pilot.sh pretrained|fixture METADATA FIRST_SHARD NATIVE_LIBRARY NEW_OUTPUT" >&2
  exit 2
fi
kind=$1; metadata=$2; shard=$3; lib=$4; out=$5
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
py=${PYTHON:-python3}
export PYTHONPATH="$repo/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
umask 077
mkdir -- "$out"
"$py" "$repo/scripts/prepare_mixtral_block.py" "$kind" --metadata "$metadata" --shard "$shard" \
  --library "$lib" --out "$out/package"
digest=$(sha256sum "$out/package/receipt.json" | cut -d' ' -f1)
args=(--kind "$kind" --receipt-sha "$digest" --package "$out/package" --library "$lib")
for mode in stream oracle; do
  "$py" "$repo/scripts/run_mixtral_block.py" "$mode" "${args[@]}" --out "$out/$mode"
done
"$py" "$repo/scripts/run_mixtral_block.py" original "${args[@]}" --out "$out/original" \
  --metadata "$metadata" --shard "$shard"
"$py" "$repo/scripts/audit_mixtral_block.py" "${args[@]}" --stream "$out/stream" \
  --oracle "$out/oracle" --original "$out/original" --output "$out/audit.json"
sha256sum "$out/audit.json"
