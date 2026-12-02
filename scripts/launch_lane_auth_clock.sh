#!/usr/bin/env bash
set -euo pipefail
: "${RC:?sealed cache study}" "${SP:?sealed profile}" "${GQ:?private trial}" "${py:?interpreter}"
cd "$GQ"
printf '%s  %s\n' e7929d1b49f71cb22a83a89062ed107f27a4bf7be5f8daa4444c98072a28c1a7 "$SP/report.json" | sha256sum -c --status
# Use the uninstrumented source from RC/host before SP.
export PYTHONPATH="$GQ:$RC/host:$RC:${PYTHONPATH:?sealed imports}"
export THIN_HOST_MIB=1536 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE
for cell in a.0.0 a.1.0 a.2.0 a.2.1 a.1.1 a.0.1; do
  mkdir -m 700 "$cell"
  (
    cd "$cell"
    IFS=. read -r tag workers block <<< "$cell"
    nvidia-smi -i "${CUDA_VISIBLE_DEVICES:?UUID}" --query-gpu=uuid,memory.used \
      --format=csv,noheader,nounits -lms 100 > board.csv &
    mon=$!
    trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M \
      -p MemorySwapMax=0 -- "$py" "$RC/reclaim_scope.py" "$py" -u "$GQ/run_lane_auth_clock.py" "$block" "$workers"
  )
  echo "sealed $cell"
done
