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
sha256sum -c --quiet rope-source.sha256
test "$(sha256sum attribution.json | cut -d' ' -f1)" = aad435b5eb85194f9f7c87ed4cb2b03e73a6a2ed8eeac9f013a01de7333d0f7e
(cd "$CL" && sha256sum -c --quiet execution.sha256)
cell() (
    mkdir -m 700 "$1"; cd "$1"
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
    mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
        -- "$py" "$RC/reclaim_scope.py" "$py" -u "$QO/warm_rope_table.py" "$2"
)
cell rope-prep prepare
(cd rope-prep && sha256sum prep.json rope.f32 > prepared.sha256)
# Two reversed resource-only pairs. Never use their clocks for a performance claim.
for c in base.0 table.0 table.1 base.1; do
    (cd rope-prep && sha256sum -c --quiet prepared.sha256)
    cell "rope-$c" "${c%.*}"
done
