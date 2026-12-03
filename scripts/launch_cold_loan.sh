#!/usr/bin/env bash
set -euo pipefail
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export CL="$PWD" OX="$(dirname "$PWD")"
test "$(dirname "$OX")" = "${PC:?}"
export PYTHONPATH="$CL:$OX:$PC:$PYTHONPATH"
unset MALLOC_ARENA_MAX MALLOC_MMAP_THRESHOLD_ MALLOC_TRIM_THRESHOLD_ GLIBC_TUNABLES
export THIN_HOST_MIB=1536 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
set -C
cell() (
 name=$1; shift
 mkdir -m 700 "$name"; cd "$name"
 nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
 mon=$!; trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
 systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
    -- "$py" "$RC/reclaim_scope.py" "$py" -u "$CL/run_cold_loan.py" "$@"
)
case "$1" in
 witness)
   (cd "$OX"; test "$(sha256sum report.json | cut -d' ' -f1)" = c6fcac524a439c861983d65bf663fff41aa04bc29ca08fda80ab500a325218d7; sha256sum -c --quiet ledger.sha256)
   sha256sum run_cold_loan.py run_down_loan.py down_loan.py fault_down_loan.py launch_cold_loan.sh > execution.sha256
   "$py" -c 'import harpq,os,unittest;harpq.__path__.insert(0,os.getcwd());unittest.main(module=None)' discover -s . -p test_cold_loan.py
   "$py" fault_down_loan.py --cold > faults.json
   export HARP_EXCHANGE_GUARDED=1
   for m in serial early; do cell "w.$m" 0 "$m" observe; done ;;
 qualify)
   sha256sum -c --quiet execution.sha256
   "$py" fault_down_loan.py --cold | cmp faults.json -
   "$py" cold_loan_panel.py witness > witness.json ;;
 clock)
   sha256sum -c --quiet execution.sha256
   "$py" cold_loan_panel.py witness | cmp witness.json -
   "$py" -c 'import json;assert json.load(open("witness.json"))["qualifies"]'
   for c in base.0 serial.0 early.0 early.1 serial.1 base.1 serial.2 early.2 base.2 base.3 early.3 serial.3; do
     cell "$c" "${c##*.}" "${c%.*}" clock
     "$py" cold_loan_panel.py cell "$c"
   done
   "$py" cold_loan_panel.py clock > report.json ;;
 *) exit 2 ;;
esac
