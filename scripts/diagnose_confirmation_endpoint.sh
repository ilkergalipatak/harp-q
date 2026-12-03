#!/usr/bin/env bash
set -euo pipefail
export CQ="$PWD" CL="$(dirname "$PWD")" OX="$(dirname "$(dirname "$PWD")")"
test "$(dirname "$OX")" = "${PC:?}"
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export PYTHONPATH="$CQ:$CL:$OX:$PC:$PYTHONPATH"
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
unset MALLOC_ARENA_MAX MALLOC_MMAP_THRESHOLD_ MALLOC_TRIM_THRESHOLD_ GLIBC_TUNABLES
set -C
(cd "$CL" && sha256sum -c --quiet execution.sha256)
sha256sum -c --quiet diagnostic.sha256
mkdir -m 700 0.base; cd 0.base
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
    -- "$py" "$RC/reclaim_scope.py" "$py" -u "$CQ/diagnose_confirmation_endpoint.py"
