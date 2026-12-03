#!/usr/bin/env bash
set -euo pipefail
cd "${WV:?}"
test "${CUDA_VISIBLE_DEVICES:?}" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
(cd "$DL" && sha256sum -c --quiet execution.sha256)
printf '%s  %s\n' 1bc0745b1900ef4ecd6e7f37777e371310332520890b8bd471df9c30318fac5a "$DL/report.json" \
 4c67908b7558c2b54a329de1288e49369dcda3f7b2cbb9cca4d4914fc10bb70c "$TP/rolling.json" \
 fc7a9dfd1f6b533ec34eeb5ebec9712ba188e6127982af53856e53e2e0860f3e "$GQ/lane.so" \
 5d918c6f7dbe6fb10d82e1fd1de70ff8cf00abf8c6697e18f64757239513e51c "$C" \
 5385f0436ac2e284ba8c5fb1488874057c29c04be72dea32add832694f381e28 /usr/lib/x86_64-linux-gnu/libcrypto.so.3 | sha256sum -c --status
export THIN_HOST_MIB=1536 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE
# Fixed for every fresh B/S/E process. Release large transient allocations
# rather than let glibc raise its dynamic mmap/trim threshold after warmup.
export MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072
set -C
cell() {
 local name=$1 mode=$2 block=$3
 shift 3
 mkdir -m 700 "$name"
 (
   cd "$name"
   nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
   mon=$!
   trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
   systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
     -- "$py" "$RC/reclaim_scope.py" "$py" -u "$WV/run_rolling_ticket.py" "$block" "$mode" "$@"
 )
 echo "completed $name"
}
case "${1:?}" in
 witness)
   sha256sum terminal_ticket.py wave_device.py run_rolling_ticket.py launch_rolling_ticket.sh audit_rolling_ticket.py fault_rolling_ticket.py > execution.sha256
   export HARP_EXCHANGE_GUARDED=1
   for m in serial early; do cell "w.$m" "$m" 0 --witness; done ;;
 clock)
   sha256sum -c --quiet execution.sha256
   "$py" audit_rolling_ticket.py witness | cmp witness.json -
   "$py" fault_rolling_ticket.py | cmp faults.json -
   for c in base.0 serial.0 early.0 early.1 serial.1 base.1 serial.2 early.2 base.2 base.3 early.3 serial.3; do
     cell "$c" "${c%.*}" "${c##*.}"
   done
   "$py" audit_rolling_ticket.py clock > report.json ;;
 *) exit 2 ;;
esac
