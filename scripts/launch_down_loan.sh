#!/usr/bin/env bash
set -euo pipefail
cd "${DL:?}"
export THIN_HOST_MIB=1536 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE
test "${CUDA_VISIBLE_DEVICES:?}" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
(cd "$LA" && sha256sum -c --quiet execution.sha256)
printf '%s  %s\n' d90da7249c4c48aaf1983bb5a97b4d9f1b3fce3492dd0548cd565df4bb5b91c8 "$MP/down-profile.json" \
 1511de79a2cc5971fa634c61c564d42121363af59a9ad278fcd5731ce6d28a51 "$MP/report.json" \
 d758f93d87aa133e2ab3d76847a2d3ed3ad6e17d6a98822adf23e04f1c0dc357 "$LA/report.json" \
 a24a6448d59ebd3fe8ef4e6fc4520807ca9c892628c804a7d3ce977ea4167dac "$LA/witness.json" \
 fc7a9dfd1f6b533ec34eeb5ebec9712ba188e6127982af53856e53e2e0860f3e "$GQ/lane.so" \
 5d918c6f7dbe6fb10d82e1fd1de70ff8cf00abf8c6697e18f64757239513e51c "$C" \
 5385f0436ac2e284ba8c5fb1488874057c29c04be72dea32add832694f381e28 /usr/lib/x86_64-linux-gnu/libcrypto.so.3 | sha256sum -c --status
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
     -- "$py" "$RC/reclaim_scope.py" "$py" -u "$DL/run_down_loan.py" "$block" "$mode" "$@"
 )
 "$py" "$LA/audit_group_lookahead.py" cell "$name" ahead "$block" > "$name/admission.json"
 echo "qualified $name"
}
case "${1:?witness or clock}" in
 witness)
   sha256sum down_loan.py run_down_loan.py launch_down_loan.sh > execution.sha256
   export HARP_EXCHANGE_GUARDED=1
   for mode in serial early; do cell "w.$mode" "$mode" 0 --witness; done ;;
 clock)
   sha256sum -c --quiet execution.sha256
   "$py" audit_down_loan.py witness | cmp witness.json -
   "$py" fault_down_loan.py | cmp faults.json -
   for c in base.0 serial.0 early.0 early.1 serial.1 base.1 serial.2 early.2 base.2 base.3 early.3 serial.3; do
     cell "$c" "${c%.*}" "${c##*.}"
   done
   "$py" audit_down_loan.py clock > report.json
   sha256sum report.json ;;
 *) exit 2 ;;
esac
