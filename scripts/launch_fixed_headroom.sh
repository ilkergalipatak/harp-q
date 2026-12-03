#!/usr/bin/env bash
set -euo pipefail
umask 077
set -C
export FX="$PWD" EH="$(dirname "$PWD")"
export CL="$(dirname "$EH")" OX="$(dirname "$(dirname "$EH")")"
test "$(dirname "$OX")" = "${PC:?}"
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export PYTHONPATH="$FX:$EH:$QO:$CL:$OX:$PC:$PYTHONPATH"
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
unset MALLOC_ARENA_MAX MALLOC_MMAP_THRESHOLD_ MALLOC_TRIM_THRESHOLD_ GLIBC_TUNABLES
trap 'r=$?; echo "$r" > terminal.status' EXIT
sha256sum -c --quiet fixture.sha256
(cd "$EH" && sha256sum -c --quiet source.sha256)
(cd "$CL" && sha256sum -c --quiet execution.sha256)
test "$(sha256sum "$EH/reserve.json" | cut -d' ' -f1)" = b793616f74b47ec8b77e694dd5fa92c414b7c2cdc1de60cc0a5f647fb3617311
for arm in adaptive.0 none.0 none.1 adaptive.1; do (
    mkdir -m 700 "$arm"; cd "$arm"
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
    mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
        -- "$py" "$RC/reclaim_scope.py" "$py" -u "$FX/measure_fixed_headroom.py" "${arm%.*}"
    "$py" "$FX/audit_fixed_headroom.py" cell "$PWD"
); done
"$py" "$FX/audit_fixed_headroom.py" report "$FX" > report.json
