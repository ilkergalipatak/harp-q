#!/usr/bin/env bash
set -euo pipefail
: "${py:?}" "${FR:?}" "${EX:?}" "${RC:?}" "${GQ:?}" "${CUDA_VISIBLE_DEVICES:?}"
cd "$EX"
export THIN_HOST_MIB=1536 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
printf '%s  %s\n' fc7a9dfd1f6b533ec34eeb5ebec9712ba188e6127982af53856e53e2e0860f3e "$GQ/lane.so" \
  5d918c6f7dbe6fb10d82e1fd1de70ff8cf00abf8c6697e18f64757239513e51c "$C" \
  5385f0436ac2e284ba8c5fb1488874057c29c04be72dea32add832694f381e28 /usr/lib/x86_64-linux-gnu/libcrypto.so.3 | sha256sum -c --status
"$py" screen_ram_exchange.py | cmp design.json -
set -C
sha256sum design.json *.py launch_ram_exchange.sh > execution.sha256
for ab in 00 10 11 01 02 12 13 03; do
  a=${ab:0:1};b=${ab:1:1}
  mkdir -m 700 "x.$a.$b"
  (
    cd "x.$a.$b"
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
    mon=$!
    trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
        -- "$py" "$RC/reclaim_scope.py" "$py" -u "$EX/run_ram_exchange.py" "$b" "$a"
  )
  "$py" audit_ram_exchange.py "$EX" "$FR" --cell "$a" "$b" > "x.$a.$b/admission.json"
  echo "qualified x.$a.$b"
done
"$py" audit_ram_exchange.py "$EX" "$FR" > report.json
sha256sum report.json
