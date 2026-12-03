#!/usr/bin/env bash
# Run exactly one pair per invocation. No registered timing or external comparison.
set -euo pipefail
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export CQ="$PWD" CL="$(dirname "$PWD")"
export OX="$(dirname "$CL")"
test "$(dirname "$OX")" = "${PC:?}"
export PYTHONPATH="$CQ:$CL:$OX:$PC:$PYTHONPATH"
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
unset MALLOC_ARENA_MAX MALLOC_MMAP_THRESHOLD_ MALLOC_TRIM_THRESHOLD_ GLIBC_TUNABLES
set -C
b=$1; [[ "$b" =~ ^[0-7]$ ]]
(cd "$CL" && sha256sum -c --quiet execution.sha256)
sha256sum -c --quiet qualification.sha256
for m in base serial early; do
    (
        mkdir -m 700 "$b.$m"; cd "$b.$m"
        nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
        mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
        systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
            -- "$py" "$RC/reclaim_scope.py" "$py" -u "$CQ/qualify_cold_endpoint.py" run "$b" "$m"
    )
    "$py" qualify_cold_endpoint.py check "$b" "$m"
done
"$py" qualify_cold_endpoint.py join "$b" > "pair.$b.json"
"$py" qualify_cold_endpoint.py join "$b" | cmp "pair.$b.json" -
