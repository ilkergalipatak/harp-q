#!/usr/bin/env bash
# One newly registered resource candidate. No timing or fallback to a weaker resource rule.
set -euo pipefail
export CQ="$PWD" CL="$(dirname "$PWD")" OX="$(dirname "$(dirname "$PWD")")"
export QP="$CL/qualify.4ZqV4N"
test "$(dirname "$OX")" = "${PC:?}"
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export PYTHONPATH="$CQ:$QO:$QP:$CL:$OX:$PC:$PYTHONPATH"
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
unset MALLOC_ARENA_MAX MALLOC_MMAP_THRESHOLD_ MALLOC_TRIM_THRESHOLD_ GLIBC_TUNABLES
set -C
b=$1; [[ "$b" =~ ^[0-7]$ ]]
(cd "$QP" && sha256sum -c --quiet qualification.sha256)
(cd "$CL" && sha256sum -c --quiet execution.sha256)
(cd "$QO" && sha256sum -c --quiet scratch-source.sha256)
sha256sum -c --quiet renewed.sha256
test "$(sha256sum "$QO/scratch-result.json" | cut -d' ' -f1)" = 654009427a4eb1ab6598c5b0eb5604ad7247dd8628e9e8dbc637afeef5685283
for mode in base serial early; do (
    mkdir -m 700 "$b.$mode"; cd "$b.$mode"
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
    mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
        -- "$py" "$RC/reclaim_scope.py" "$py" -u "$CQ/qualify_renewed_endpoint.py" run "$b" "$mode"
); "$py" qualify_renewed_endpoint.py check "$b" "$mode"; done
"$py" qualify_renewed_endpoint.py join "$b" > "pair.$b.json"
"$py" qualify_renewed_endpoint.py join "$b" | cmp "pair.$b.json" -
