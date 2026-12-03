#!/usr/bin/env bash
set -euo pipefail
cd "${WV:?}"; sha256sum -c --quiet execution.sha256
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export THIN_HOST_MIB=1536 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE HARP_EXCHANGE_GUARDED=1
for m in default bounded; do
  ( set -C; mkdir -m 700 "probe.$m"; cd "probe.$m"
    if test "$m" = bounded; then export MALLOC_ARENA_MAX=2; else unset MALLOC_ARENA_MAX; fi
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
    mon=$!
    trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
    set +e
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
      -- "$py" "$RC/reclaim_scope.py" "$py" -u "$WV/probe_wave_memory.py" > worker.log 2>&1
    rc=$?; set -e
    test -s memory-probe.json; test -s scope.json
    if test "$rc" -ne 0; then test -s rejected-step.json; fi
    echo "$m status $rc"
  )
done
