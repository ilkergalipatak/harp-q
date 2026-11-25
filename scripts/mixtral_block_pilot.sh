#!/usr/bin/env bash
# No network. Use only a supplied first shard and reserve a new experiment directory.
set -euo pipefail
if [[ ( $# != 5 && $# != 6 ) || ( $1 != pretrained && $1 != fixture ) || ( $# == 6 && $6 != --traffic ) ]]; then
  echo "usage: bash scripts/mixtral_block_pilot.sh pretrained|fixture METADATA FIRST_SHARD NATIVE_LIBRARY NEW_OUTPUT [--traffic]" >&2
  exit 2
fi
kind=$1; metadata=$2; shard=$3; lib=$4; out=$5
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
py=${PYTHON:-python3}
export PYTHONPATH="$repo/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
umask 077
if [[ $# == 6 ]]; then
  "$py" -c 'import ctypes,sys; from pathlib import Path; getattr(ctypes.CDLL(str(Path(sys.argv[1]).resolve())),"__wrap_io_uring_submit")' "$lib"
fi
mkdir -- "$out"
"$py" "$repo/scripts/prepare_mixtral_block.py" "$kind" --metadata "$metadata" --shard "$shard" \
  --library "$lib" --out "$out/package"
digest=$(sha256sum "$out/package/receipt.json" | cut -d' ' -f1)
args=(--kind "$kind" --receipt-sha "$digest" --package "$out/package" --library "$lib")
if [[ $# == 6 ]]; then
  for mode in stream all-experts; do
    PYTHONPATH="$repo/scripts:$PYTHONPATH" "$py" -c 'from budget_scope import cold_private
from pathlib import Path
import sys
root=Path(sys.argv[1]); files=sorted(f for f in (root/"package").rglob("*") if f.is_file())
print("cold pages:",cold_private(root,files))' "$out" >"$out/cold-$mode"
    "$py" "$repo/scripts/run_mixtral_block.py" "$mode" "${args[@]}" --io-witness --out "$out/$mode" 2>"$out/$mode.trace"
  done
else
  "$py" "$repo/scripts/run_mixtral_block.py" stream "${args[@]}" --out "$out/stream"
fi
"$py" "$repo/scripts/run_mixtral_block.py" oracle "${args[@]}" --out "$out/oracle"
"$py" "$repo/scripts/run_mixtral_block.py" original "${args[@]}" --out "$out/original" \
  --metadata "$metadata" --shard "$shard"
"$py" "$repo/scripts/audit_mixtral_block.py" "${args[@]}" --stream "$out/stream" \
  --oracle "$out/oracle" --original "$out/original" --output "$out/audit.json"
sha256sum "$out/audit.json"
if [[ $# == 6 ]]; then
  "$py" "$repo/scripts/audit_mixtral_traffic.py" --kind "$kind" --library "$lib" --root "$out" \
    --receipt-sha "$digest" --output "$out/traffic.json"
fi
