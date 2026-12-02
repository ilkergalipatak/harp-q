#!/usr/bin/env bash
set -euo pipefail
: "${RC:?sealed two-tier directory}" "${SP:?private study}" "${py:?interpreter}"
cd "$SP"
printf '%s  %s\n' 84e1643fd48e879726293ef41eff4eb6a201d272e920af475137fee6c1f4313a "$RC/report.json" | sha256sum -c --status
export PYTHONPATH="$SP:$RC/host:$RC:${PYTHONPATH:?archived sources}"
export THIN_HOST_MIB=1536
for block in 0 1; do
  mkdir -m 700 "b.$block"
  (
    cd "b.$block"
    nvidia-smi -i "${CUDA_VISIBLE_DEVICES:?UUID}" --query-gpu=uuid,memory.used \
      --format=csv,noheader,nounits -lms 100 > board.csv &
    mon=$!
    trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M \
      -p MemorySwapMax=0 -- "$py" "$RC/reclaim_scope.py" "$py" -u "$SP/run_stream_spans.py" "$block"
  )
  echo "sealed b.$block"
done
