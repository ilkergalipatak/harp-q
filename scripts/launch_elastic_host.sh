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
(cd "$CL" && sha256sum -c --quiet execution.sha256)
(cd "$QO" && sha256sum -c --quiet scratch-source.sha256)
test "$(sha256sum "$CL/renewed-clock-p0.lgibl9/0.base/scope.json" | cut -d' ' -f1)" = 24cb6f18a1079a7760be23f46f3f03e69e7a319e1d631791da704fe3651742e6
for c in all.0 adaptive.0 none.0 none.1 adaptive.1 all.1; do (
    mkdir -m 700 "$c"; cd "$c"
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
    mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
        -- "$py" "$RC/reclaim_scope.py" "$py" -u "$EH/measure_elastic_host.py" "${c%.*}"
); done
