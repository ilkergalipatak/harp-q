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
sha256sum -c --quiet scratch-source.sha256
test "$(sha256sum rope-result.json | cut -d' ' -f1)" = 637cdb634abf79f01e5f7d97644e018e4cf6f281e39f97289e1b9c6660728537
(cd "$CL" && sha256sum -c --quiet execution.sha256)
for c in base.0 renew.0 renew.1 base.1; do (
    mkdir -m 700 "scratch-$c"; cd "scratch-$c"
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
    mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
        -- "$py" "$RC/reclaim_scope.py" "$py" -u "$QO/warm_scratch_handoff.py" "${c%.*}"
); done
