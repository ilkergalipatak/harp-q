#!/usr/bin/env bash
set -euo pipefail
cd "${MP:?}"
sha256sum -c --quiet execution.sha256
mode=$("$py" -c 'import json; from pathlib import Path; r=json.loads(Path("report.json").read_bytes()); passed=all(v["pass"] for v in r["comparisons"].values()); assert not passed or not json.loads(Path("external/report.json").read_bytes())["comparison"]["pass"]; print("early" if passed else "base")')
test -s screen.json
test "${CUDA_VISIBLE_DEVICES:?}" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export THIN_HOST_MIB=1536 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE HARP_EXCHANGE_GUARDED=1
set -C
mkdir -m 700 "down.$mode"
(
 cd "down.$mode"
 nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
 mon=$!
 trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
 systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
   -- "$py" "$RC/reclaim_scope.py" "$py" -u "$MP/observe_down_demand.py" "$mode"
)
"$py" audit_down_demand.py "$mode" > down-profile.json
sha256sum down-profile.json
