#!/usr/bin/env bash
set -euo pipefail
umask 077
set -C
root="$PWD"
trap 'r=$?; echo "$r" > terminal.status' EXIT
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
# Windows interop failed from the long WSL evidence cwd; only the Windows
# query changes to a short cwd, never the worker or evidence destination.
(cd /tmp && timeout 15 /mnt/c/Windows/System32/nvidia-smi.exe -i 0 \
    --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits) | tr -d '\r' > windows-idle-ok.txt
test "$(cat windows-idle-ok.txt)" = "$CUDA_VISIBLE_DEVICES, 0, 0"
test "$(nvidia-smi -i 0 --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)" = "$CUDA_VISIBLE_DEVICES, 0, 0"
sha256sum --quiet -c native-sources.sha256
seal=$("$py" -c "import json;print(json.load(open('prepare.json'))['cubin'])")
test "$(sha256sum emit.cubin | cut -d' ' -f1)" = "$seal"
include=$("$py" -c "import sysconfig;print(sysconfig.get_paths()['purelib']+'/nvidia/cuda_runtime/include')")
g++ --version > toolchain.txt
g++ -std=c++17 -O3 -Wall -Wextra -Werror -I"$include" -I. sealed_first_extent.cpp \
    -L/usr/lib/wsl/lib -Wl,-rpath,/usr/lib/wsl/lib -l:libcuda.so.1 -ldl -o expand
ldd ./expand > dependencies.txt
if grep -E 'not found|libtorch|libtriton|libcublas|libpython' dependencies.txt; then exit 1; fi
mkdir -m 700 rejected
(
    cd rejected
    # A fresh sparse file of the right logical size, zero allocated data, no weights copied.
    bad=$(mktemp "$PWD/invalid.XXXXXX")
    truncate -s 2253774848 "$bad"
    test "$(stat -c %b "$bad")" = 0
    rc=0
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
        -- "$py" "$RC/reclaim_scope.py" "$root/expand" "$bad" "$root/emit.cubin" "$seal" > out.log 2> error.log || rc=$?
    test "$rc" -eq 3 && grep -Fxq 'input seal rejected before CUDA initialization' error.log && test ! -s out.log
)
for arm in first second; do (
    mkdir -m 700 "$arm"; cd "$arm"
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
    mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
        -- "$py" "$RC/reclaim_scope.py" "$root/expand" "$TWIN/common.pack" "$root/emit.cubin" "$seal" > result.json
); done
