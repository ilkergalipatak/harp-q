#!/usr/bin/env bash
set -euo pipefail
umask 077
set -C
export FX="$PWD" EH="$(dirname "$PWD")" CL="$(dirname "$(dirname "$PWD")")"
export OX="$(dirname "$CL")"
test "$(dirname "$OX")" = "${PC:?}"
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export PYTHONPATH="$FX:$EH:$QO:$CL:$OX:$PC:$PYTHONPATH"
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
unset MALLOC_ARENA_MAX MALLOC_MMAP_THRESHOLD_ MALLOC_TRIM_THRESHOLD_ GLIBC_TUNABLES
trap 'r=$?; echo "$r" > terminal.status' EXIT
sha256sum --quiet -c sources.sha256
(cd "$EH" && sha256sum --quiet -c source.sha256)
test "$(sha256sum "$EH/first-charge-v2.CWEamk/report.json" | cut -d' ' -f1)" = f48c4898d784c3e842175af0036792826584f77d2d9da7b53e51441c710b1985
for arm in first second; do (
    mkdir -m 700 "$arm"; cd "$arm"
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
        -- "$py" "$RC/reclaim_scope.py" "$py" -u "$FX/observe_library_import.py"
); done
