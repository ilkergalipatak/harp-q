#!/usr/bin/env bash
set -euo pipefail
set -C
umask 077
ulimit -c 0
export FX="$PWD" EH="$(dirname "$PWD")" CL="$(dirname "$(dirname "$PWD")")"
export OX="$(dirname "$CL")"
test "$(dirname "$OX")" = "${PC:?}"
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export PYTHONPATH="$FX:$EH:$QO:$CL:$OX:$PC:$PYTHONPATH"
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
unset MALLOC_ARENA_MAX MALLOC_MMAP_THRESHOLD_ MALLOC_TRIM_THRESHOLD_ GLIBC_TUNABLES
trap 'rc=$?; echo "$rc" > panel.status' EXIT
sha256sum -c --quiet capture.sha256
(cd "$EH" && sha256sum -c --quiet source.sha256)
(cd "$CL" && sha256sum -c --quiet execution.sha256)
(cd "$QO" && sha256sum -c --quiet scratch-source.sha256)
. "$FX/packet_idle.sh"
rows=(0 1 2 3)
if [[ -n "${VERIFIED_FIRST:-}" ]]; then
    # Preserve the failed supervisor and reuse only its previously completed row.
    test "$(dirname "$VERIFIED_FIRST")" = "$EH"
    test "$(cat "$VERIFIED_FIRST/panel.status")" = 1
    test "$(cat "$VERIFIED_FIRST/row.1/idle.txt")" = "$CUDA_VISIBLE_DEVICES, 0, 1"
    test ! -e "$VERIFIED_FIRST/row.1/scope.json"
    test "$(sha256sum "$VERIFIED_FIRST/capture_packet_panel.py" | cut -d' ' -f1)" = "$(sha256sum capture_packet_panel.py | cut -d' ' -f1)"
    "$py" -c 'import json,sys,pathlib;d=pathlib.Path(sys.argv[1]);assert json.loads((d/"scope.json").read_bytes())["status"]==0 and json.loads((d/"panel.json").read_bytes())["row"]==0' "$VERIFIED_FIRST/row.0"
    ln -s "$VERIFIED_FIRST/row.0" row.0
    rows=(1 2 3)
fi
for row in "${rows[@]}"; do (
    mkdir -m 700 "row.$row"; cd "row.$row"
    probe_board() { (cd /tmp && timeout 15 /mnt/c/Windows/System32/nvidia-smi.exe -i 0 --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits) | tr -d '\r'; }
    wait_packet_idle "$CUDA_VISIBLE_DEVICES" 30 1 probe_board
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
    mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
        -- "$py" "$RC/reclaim_scope.py" "$py" -u "$FX/capture_packet_panel.py" "$row"
); done
