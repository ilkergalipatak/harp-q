#!/usr/bin/env bash
# Conditional diagnostic only, never in parallel with the primary clocks.
set -euo pipefail
: "${FR:?completed replication}" "${GQ:?group library}" "${SP:?CUPTI library}" "${RC:?scopes}" "${OP:?new private study}" "${py:?interpreter}"
cd "$OP"
export PYTHONPATH="$OP:$FR:$GQ:$RC/host:$RC:${PYTHONPATH:?sealed imports}"
export THIN_HOST_MIB=1536 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE
printf '%s  %s\n' 701611f99c29d373b55ad1a3981bebe943dc69548718583f1506a4524db805a0 "$SP/trace.so" \
    fc7a9dfd1f6b533ec34eeb5ebec9712ba188e6127982af53856e53e2e0860f3e "$GQ/lane.so" | sha256sum -c --status
"$py" -c 'import json,os;from pathlib import Path
from harpq.integrity import sha256_file as h
p=Path(os.environ["FR"])/"report.json";v=json.loads(p.read_bytes())
assert v["design"]=="827f855275a1609470d1aa5d3cb7fe478ebecdd8287461758b663a59005adc5e" and v["within"] and v["internal"]["pass"] and not v["external"]["pass"]
with open("parent.sha256","x") as f: print(h(p),file=f)'
for b in 0 1 2 3; do
  mkdir -m 700 "b.$b"
  (
    cd "b.$b"
    nvidia-smi -i "${CUDA_VISIBLE_DEVICES:?UUID}" --query-gpu=uuid,memory.used \
      --format=csv,noheader,nounits -lms 100 > board.csv &
    mon=$!
    trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M \
      -p MemorySwapMax=0 -- "$py" "$RC/reclaim_scope.py" "$py" -u "$OP/run_stream_spans.py" \
      "$((b % 2))" --optimized-panel "$b"
  )
  echo "sealed optimized b.$b"
done
