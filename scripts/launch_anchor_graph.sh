#!/usr/bin/env bash
set -Ceuo pipefail
umask 077
ulimit -c 0
export FX="$PWD" EH="$(dirname "$PWD")" CL="$(dirname "$(dirname "$PWD")")"
export OX="$(dirname "$CL")"
test "$(dirname "$OX")" = "${PC:?}"
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export PYTHONPATH="$FX:$EH:$QO:$CL:$OX:$PC:$PYTHONPATH"
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
unset MALLOC_ARENA_MAX MALLOC_MMAP_THRESHOLD_ MALLOC_TRIM_THRESHOLD_ GLIBC_TUNABLES
obs=
args=()
if [[ "$#" == 1 && "$1" == --greedy ]]; then args=(--greedy); elif [[ "$#" != 0 ]]; then exit 2; fi
trap 'rc=$?; if [[ -n "$obs" ]]; then kill "$obs" 2>/dev/null || true; fi; echo "$rc" > "$FX/graph.status"' EXIT
sha256sum -c --quiet deploy.sha256
sha256sum -c --quiet graph-source.sha256
(cd "$ANCHOR" && printf '%s\n' 'd768ad484ba9d653f4eeb35ba95cbfe6cefdf8ad45fe4dc182a5fddffc960e06  anchor/base.pack' '47dcea2c8a69543bc27b1d1017ba45aba2730ae7cc470663bb0419753e4e1734  anchor/low.pack' | sha256sum -c --quiet)
(cd "$EH" && sha256sum -c --quiet source.sha256)
(cd "$CL" && sha256sum -c --quiet execution.sha256)
(cd "$QO" && sha256sum -c --quiet scratch-source.sha256)
. "$FX/packet_idle.sh"
for row in 0 1 2 3; do
    mkdir -m 700 "row.$row"; cd "row.$row"
    export KV_OBSERVER="harpq-kv-$(cat /proc/sys/kernel/random/uuid)"
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 systemd-run --user --scope --quiet -p MemoryHigh=220M -p MemoryMax=300M -p MemorySwapMax=0 \
        -- "$py" "$FX/observe_anchor_kv.py" > observer.log 2>&1 &
    obs=$!
    for ((i=0;i<150;i++)); do [[ ! -f observer.ready ]] || break; kill -0 "$obs"; sleep .1; done
    test -f observer.ready
    for arm in stock full partial warm; do (
        mkdir -m 700 "$arm"; cd "$arm"
        probe_board() { (cd /tmp && timeout 15 /mnt/c/Windows/System32/nvidia-smi.exe -i 0 --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits) | tr -d '\r'; }
        wait_packet_idle "$CUDA_VISIBLE_DEVICES" 30 1 probe_board
        nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
        mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
        systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
            -- "$py" "$RC/reclaim_scope.py" "$py" -u "$FX/run_anchor_graph.py" "$row" "$arm" "${args[@]}" > model.log 2>&1
    ); done
    wait "$obs";obs=
    test -s kv.json;cd "$FX"
done
