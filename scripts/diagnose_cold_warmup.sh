#!/usr/bin/env bash
# Run from the diagnostic leaf, never from one of the qualification cells.
set -euo pipefail
export CQ="$PWD" CL="$(dirname "$PWD")" OX="$(dirname "$(dirname "$PWD")")"
test "$(dirname "$OX")" = "${PC:?}"
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export PYTHONPATH="$CQ:$CL:$OX:$PC:$PYTHONPATH"
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
unset MALLOC_ARENA_MAX MALLOC_MMAP_THRESHOLD_ MALLOC_TRIM_THRESHOLD_ GLIBC_TUNABLES
set -C
(cd "$CL" && sha256sum -c --quiet execution.sha256)
sha256sum -c --quiet warm.sha256
mkdir -m 700 warm-only; cd warm-only
systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
    -- "$py" "$RC/reclaim_scope.py" "$py" -u "$CQ/diagnose_cold_warmup.py"
