#!/usr/bin/env bash
# Start only after the primary trial is sealed; never overwrite an interrupted cell.
set -euo pipefail
: "${RC:?private reclaim study}" "${py:?experiment interpreter}"
test -s "$RC/h.1/1.packed.json"
test -s "$RC/h.1/scope.json"
export PYTHONPATH="$RC/host:$RC:${PYTHONPATH:?sealed worker paths}"
export THIN_HOST_MIB=1536
for block in 0 1; do
  cell="$RC/host/h.$block"
  mkdir -m 700 "$cell"
  (
    cd "$cell"
    nvidia-smi -i "${CUDA_VISIBLE_DEVICES:?physical GPU 0 UUID}" \
      --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
    mon=$!
    trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M \
      -p MemorySwapMax=0 -- "$py" "$RC/reclaim_scope.py" "$py" -u \
      "$RC/host/run_packed_thin.py" "$block" --archive-worker --host-cache
  )
  echo "sealed host/h.$block"
done
