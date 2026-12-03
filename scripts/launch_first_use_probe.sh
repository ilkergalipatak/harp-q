#!/usr/bin/env bash
set -euo pipefail
export QO="$PWD" CQ="$(dirname "$PWD")"
export CL="$(dirname "$CQ")" OX="$(dirname "$(dirname "$CQ")")"
test "$(dirname "$OX")" = "${PC:?}"
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export PYTHONPATH="$QO:$CQ:$CL:$OX:$PC:$PYTHONPATH"
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
unset MALLOC_ARENA_MAX MALLOC_MMAP_THRESHOLD_ MALLOC_TRIM_THRESHOLD_ GLIBC_TUNABLES
set -C
sha256sum -c --quiet source.sha256
sha256sum -c --quiet runtime.sha256
(cd "$CL" && sha256sum -c --quiet execution.sha256)
(cd "$CQ" && sha256sum -c --quiet warm.sha256)
mkdir -m 700 runtime; cd runtime
systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
    -- "$py" "$RC/reclaim_scope.py" "$py" -u "$QO/locate_warm_runtime.py"
