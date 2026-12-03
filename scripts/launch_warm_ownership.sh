#!/usr/bin/env bash
set -euo pipefail
export QO="$PWD" CQ="$(dirname "$PWD")"
export CL="$(dirname "$CQ")" OX="$(dirname "$(dirname "$CQ")")"
test "$(dirname "$OX")" = "${PC:?}"
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export PYTHONPATH="$QO:$CL:$OX:$PC:$PYTHONPATH"
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
unset MALLOC_ARENA_MAX MALLOC_MMAP_THRESHOLD_ MALLOC_TRIM_THRESHOLD_ GLIBC_TUNABLES
set -C
(cd "$CL" && sha256sum -c --quiet execution.sha256)
test "$(sha256sum "$CQ/pressure.verified.json" | cut -d' ' -f1)" = 7fa77cbd6fa6f1bdfcee9a94ed9e78885948eee853fd55083a1626f3d14146fe
sha256sum -c --quiet source.sha256
mkdir -m 700 witness; cd witness
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
    -- "$py" "$RC/reclaim_scope.py" "$py" -u "$QO/measure_warm_ownership.py"
