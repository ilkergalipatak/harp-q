#!/usr/bin/env bash
set -euo pipefail
set -C
umask 077
export FX="$PWD" EH="$(dirname "$PWD")" CL="$(dirname "$(dirname "$PWD")")"
export OX="$(dirname "$CL")"
test "$(dirname "$OX")" = "${PC:?}"
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
trap 'rc=$?; echo "$rc" > terminal.status' EXIT
export PYTHONPATH="$FX:$EH:$QO:$CL:$OX:$PC:$PYTHONPATH"
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
unset MALLOC_ARENA_MAX MALLOC_MMAP_THRESHOLD_ MALLOC_TRIM_THRESHOLD_ GLIBC_TUNABLES
sha256sum -c --quiet source.sha256
(cd "$EH" && sha256sum -c --quiet source.sha256)
(cd "$CL" && sha256sum -c --quiet execution.sha256)
(cd "$QO" && sha256sum -c --quiet scratch-source.sha256)
test "$(sha256sum "$SEALED/report.json" | cut -d' ' -f1)" = c91ecaae02618323d3434754211ccf8c74fe373ebe457d455887be8369db3468
site=$("$py" -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
g++ --version > compiler.txt
g++ -std=c++17 -Wall -Wextra -Werror -O2 -shared -fPIC live_projection.cpp \
   -I"$site/nvidia/cuda_runtime/include" -I"$site/nvidia/cublas/include" \
   -I"$site/triton/backends/nvidia/include" -L/usr/lib/wsl/lib -L"$site/nvidia/cublas/lib" \
   -Wl,-rpath,/usr/lib/wsl/lib -Wl,-rpath,"$site/nvidia/cublas/lib" -l:libcuda.so.1 -l:libcublas.so.12 -o live.so
ldd ./live.so > linked.txt
if grep -E 'not found|libtorch|libtriton|libpython' linked.txt; then exit 1; fi
for arm in reference native.0 native.1; do (
    mkdir -m 700 "$arm"; cd "$arm"
    (cd /tmp && timeout 15 /mnt/c/Windows/System32/nvidia-smi.exe -i 0 \
        --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits) | tr -d '\r' > idle.txt
    test "$(cat idle.txt)" = "$CUDA_VISIBLE_DEVICES, 0, 0"
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
    mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
        -- "$py" "$RC/reclaim_scope.py" "$py" -u "$FX/measure_live_projection.py" "${arm%.*}"
    if test "$arm" != reference; then
        cmp projection.jsonl "$FX/reference/projection.jsonl"
        cmp scores.f32 "$FX/reference/scores.f32"
    fi
); done
