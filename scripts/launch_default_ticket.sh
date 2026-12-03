#!/usr/bin/env bash
set -euo pipefail
cd "${PC:?}"; set -C
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
(cd "$WV" && sha256sum -c --quiet execution.sha256)
unset MALLOC_ARENA_MAX GLIBC_TUNABLES MALLOC_TRIM_THRESHOLD_ MALLOC_MMAP_THRESHOLD_
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
cell() {
 local name=$1; shift
 mkdir -m 700 "$name"
 ( cd "$name"
   nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
   mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
   systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
      -- "$py" "$RC/reclaim_scope.py" "$py" -u "$@"
 )
}
case "$1" in
 witness)
   sha256sum default_ticket_panel.py observe_exchange_addresses.py launch_default_ticket.sh > execution.sha256
   "$py" "$WV/fault_rolling_ticket.py" > faults.json
   cmp faults.json "$WV/faults.json"
   export HARP_EXCHANGE_GUARDED=1
   for m in serial early; do cell "w.$m" "$PC/default_ticket_panel.py" observe "$m"; done
   "$py" default_ticket_panel.py witness > witness.json ;;
 clock)
   sha256sum -c --quiet execution.sha256
   "$py" default_ticket_panel.py witness | cmp witness.json -
   "$py" "$WV/fault_rolling_ticket.py" | cmp faults.json -
   for c in base.0 serial.0 early.0 early.1 serial.1 base.1 serial.2 early.2 base.2 base.3 early.3 serial.3; do
     cell "$c" "$WV/run_rolling_ticket.py" "${c##*.}" "${c%.*}"
     "$py" default_ticket_panel.py cell "$c" "${c##*.}"
   done
   "$py" default_ticket_panel.py clock > report.json ;;
 *) exit 2 ;;
esac
