#!/usr/bin/env bash
set -euo pipefail
export EH="$PWD" CL="$(dirname "$PWD")" OX="$(dirname "$(dirname "$PWD")")"
test "$(dirname "$OX")" = "${PC:?}"
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export PYTHONPATH="$EH:$QO:$CL:$OX:$PC:$PYTHONPATH"
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
unset MALLOC_ARENA_MAX MALLOC_MMAP_THRESHOLD_ MALLOC_TRIM_THRESHOLD_ GLIBC_TUNABLES
set -C
sha256sum -c --quiet source.sha256
sha256sum -c --quiet witness.sha256
test "$(sha256sum report.json | cut -d' ' -f1)" = 7c30952166f1b99cefe7eb6d9878cace52070b36a72db496ec54d75abd5d4355
for i in 0 1; do (
    mkdir -m 700 "witness.$i"; cd "witness.$i"
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
    mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
        -- "$py" "$RC/reclaim_scope.py" "$py" -u "$EH/observe_host_reserve.py"
); done
