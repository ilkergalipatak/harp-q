#!/usr/bin/env bash
set -euo pipefail
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
test "$(dirname "$PWD")" = "${PC:?}"
export CPREF="$PWD" PYTHONPATH="$PWD:$PC:$PYTHONPATH"
unset MALLOC_ARENA_MAX GLIBC_TUNABLES MALLOC_TRIM_THRESHOLD_ MALLOC_MMAP_THRESHOLD_
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE HARP_EXCHANGE_GUARDED=1
(cd "$PC"; test "$(sha256sum ledger.sha256 | cut -d' ' -f1)" = 2101840fce6daa60090b8372148c3c033bd964ba598264b724aa6c743202b024; sha256sum -c --quiet ledger.sha256)
set -C
sha256sum observe_cold_prefill.py prefill_ownership.py launch_cold_prefill.sh > execution.sha256
mkdir -m 700 probe
cd probe
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
    -- "$py" "$RC/reclaim_scope.py" "$py" -u "$CPREF/observe_cold_prefill.py"
