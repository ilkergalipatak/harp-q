#!/usr/bin/env bash
set -euo pipefail
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
cd "${PC:?}"; set -C
(cd "$WV" && sha256sum -c --quiet execution.sha256)
unset MALLOC_ARENA_MAX GLIBC_TUNABLES MALLOC_TRIM_THRESHOLD_ MALLOC_MMAP_THRESHOLD_
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
mkdir -m 700 profile
(
 cd profile
 nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
 mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
 systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
   -- "$py" "$RC/reclaim_scope.py" "$py" -u "$PC/profile_parent_copies.py" worker
)
"$py" profile_parent_copies.py audit > copies.json
