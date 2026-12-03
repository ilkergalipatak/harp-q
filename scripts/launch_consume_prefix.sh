#!/usr/bin/env bash
set -euo pipefail
set -C
umask 077
ulimit -c 0
export FX="$PWD" EH="$(dirname "${PKG:?existing authenticated weight package required}")" CL="$(dirname "$(dirname "$PKG")")"
test "$(dirname "$FX")" = "$EH" && test "$FX" != "$PKG"
export OX="$(dirname "$CL")"
test "$(dirname "$OX")" = "${PC:?}"
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export PYTHONPATH="$FX:$PKG:$EH:$QO:$CL:$OX:$PC:$PYTHONPATH"
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
unset MALLOC_ARENA_MAX MALLOC_MMAP_THRESHOLD_ MALLOC_TRIM_THRESHOLD_ GLIBC_TUNABLES
observer=
trap 'rc=$?; if test -n "$observer"; then kill "$observer" 2>/dev/null || true; fi; echo "$rc" > consume.status' EXIT
sha256sum -c --quiet live-source.sha256
(cd "$CL" && sha256sum -c --quiet execution.sha256)
(cd "$QO" && sha256sum -c --quiet scratch-source.sha256)
test "$(sha256sum "$PKG/prepare.json" | cut -d' ' -f1)" = 5a6952eb85ab7af05aa5567eada3604d9b9697af3d79c0cbce984ffc1097fca3
export KV_OBSERVER="harpq-kv-$(cat /proc/sys/kernel/random/uuid)"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 systemd-run --user --scope --quiet -p MemoryHigh=220M -p MemoryMax=300M -p MemorySwapMax=0 \
    -- "$py" "$FX/live_kv.py" > observer.log 2>&1 &
observer=$!
for ((i=0;i<150;i++)); do test ! -f observer.ready || break; kill -0 "$observer"; sleep .1; done
test -f observer.ready
for arm in oracle native.0 native.1; do (
    mkdir -m 700 "$arm"; cd "$arm"
    (cd /tmp && timeout 15 /mnt/c/Windows/System32/nvidia-smi.exe -i 0 --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits) | tr -d '\r' > idle.txt
    test "$(cat idle.txt)" = "$CUDA_VISIBLE_DEVICES, 0, 0"
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
    mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
       -- "$py" "$RC/reclaim_scope.py" "$py" -u "$FX/consume_live_prefix.py" "${arm%.*}"
); done
wait "$observer"; observer=
test -s ram-kv.json
