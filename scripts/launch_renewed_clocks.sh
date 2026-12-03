#!/usr/bin/env bash
# Fresh timing scopes only. No automatic retry, promotion, or benchmark on another GPU.
set -euo pipefail
export P0="$PWD" CL="$(dirname "$PWD")" OX="$(dirname "$(dirname "$PWD")")"
export CQ="$P0" QP="$CL/qualify.4ZqV4N" QR="$CL/renewed-ssh.g5bp52"
test "$(dirname "$P1")" = "$CL"; test "$P0" != "$P1"; test "$(dirname "$OX")" = "${PC:?}"
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export PYTHONPATH="$P0:$QR:$QO:$QP:$CL:$OX:$PC:$PYTHONPATH"
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
unset MALLOC_ARENA_MAX MALLOC_MMAP_THRESHOLD_ MALLOC_TRIM_THRESHOLD_ GLIBC_TUNABLES
set -C
sha256sum -c --quiet clock-source.sha256
(cd "$QR" && sha256sum -c --quiet renewed.sha256 && sha256sum -c --quiet sweep.sha256)
(cd "$QP" && sha256sum -c --quiet qualification.sha256)
(cd "$CL" && sha256sum -c --quiet execution.sha256)
(cd "$QO" && sha256sum -c --quiet scratch-source.sha256)
panel() { "$py" "$P0/renewed_clock_panel.py" "$@"; }
case "$1" in
 run)
    echo $$ > supervisor.pid
    trap 'rc=$?; echo "$rc" > terminal.status' EXIT
    panel plan > plan.tsv
    while IFS=$'\t' read -r p b m; do
        root=$P0; if test "$p" = 1; then root=$P1; fi
        cell="$root/$b.$m"; mkdir -m 700 "$cell"
        (
            cd "$cell"
            nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
            mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
            systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
                -- "$py" "$RC/reclaim_scope.py" "$py" -u "$P0/renewed_clock_panel.py" run "$p" "$b" "$m"
        ) </dev/null
        panel verify "$p" "$b" "$m" > "$cell/cell.json"
        printf '%s\t%s\t%s\n' "$p" "$b" "$m" >> checked.tsv
    done < plan.tsv
    panel report > report.json; panel report | cmp report.json - ;;
 replay) panel report | cmp report.json - ;;
 *) exit 2 ;;
esac
