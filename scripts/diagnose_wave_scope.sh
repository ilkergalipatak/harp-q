#!/usr/bin/env bash
set -euo pipefail
cd "${WV:?}"
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
sha256sum -c --quiet execution.sha256
export THIN_HOST_MIB=1536 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE HARP_EXCHANGE_GUARDED=1
set -C
cd "${DX:?fresh diagnostic leaf}"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
mon=$!
trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
  -- "$py" "$RC/reclaim_scope.py" "$py" -u "$DX/diagnose_wave_admission.py"
