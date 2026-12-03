#!/usr/bin/env bash
set -euo pipefail
: "${LA:?}" "${FR:?}" "${SP:?}" "${EX:?}" "${GQ:?}" "${PRG:?}" "${py:?}" "${RC:?}"
cd "$LA"
export THIN_HOST_MIB=1536 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE
test "${CUDA_VISIBLE_DEVICES:?}" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
printf '%s  %s\n' 62444be5aa15a22bbd938bc70457b75a856aa8e8cb85d4c689d5941b10d76bb1 "$EX/report.json" \
  c93a850be75eea4c45f72ca95b3e1a70c9528181ebcf2f267491b9ddc97a8b25 "$PRG/report.json" \
  6c574383163696d4fe6bd11a4c86f415665a42f7174ecce328dae1f19a6be86a "$FR/report.json" \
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
      -- "$py" "$RC/reclaim_scope.py" "$py" -u "$LA/run_group_lookahead.py" "$block" "$mode" "$@"
  )
  "$py" audit_group_lookahead.py cell "$name" "$mode" "$block" > "$name/admission.json"
  echo "qualified $name"
}
case "${1:?witness or clock}" in
 witness)
   export HARP_EXCHANGE_GUARDED=1
   sha256sum group_lookahead.py run_group_lookahead.py audit_ram_exchange.py launch_group_lookahead.sh audit_group_lookahead.py > execution.sha256
   for mode in serial ahead; do cell "w.$mode" "$mode" 0 --witness; done
   "$py" audit_group_lookahead.py witness > witness.json
   sha256sum witness.json ;;
 clock)
   sha256sum -c --quiet execution.sha256
   "$py" audit_group_lookahead.py witness | cmp witness.json -
   for c in inc.0 serial.0 ahead.0 ahead.1 serial.1 inc.1 serial.2 ahead.2 inc.2 inc.3 ahead.3 serial.3; do
     cell "$c" "${c%.*}" "${c##*.}"
   done
   "$py" audit_group_lookahead.py clock > report.json
   sha256sum report.json ;;
 *) exit 2 ;;
esac
