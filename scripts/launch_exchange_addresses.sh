#!/usr/bin/env bash
set -euo pipefail
: "${py:?}" "${AD:?}" "${EX:?}" "${FR:?}" "${SP:?}" "${RC:?}" "${CUDA_VISIBLE_DEVICES:?}"
cd "$AD"
set -C
if [[ ${HARP_EXCHANGE_GUARDED:-0} == 1 ]]; then echo 10000000 > guard.ns; fi
export THIN_HOST_MIB=1536 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
"$py" "$EX/audit_ram_exchange.py" "$EX" "$FR" | cmp "$EX/report.json" -
(cd "$EX" && sha256sum --quiet -c execution.sha256)
sha256sum "$EX/report.json" | cut -d' ' -f1 > clock.sha256
ln "$EX/design.json" design.json
for a in 0 1; do
  mkdir -m 700 "x.$a.0"
  (
    cd "x.$a.0"
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
    mon=$!
    trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
    systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
        -- "$py" "$RC/reclaim_scope.py" "$py" -u "$AD/observe_exchange_addresses.py" "$a"
  )
  "$py" "$EX/audit_ram_exchange.py" "$AD" "$FR" --cell "$a" 0 > "x.$a.0/admission.json"
  echo "qualified address witness $a"
done
"$py" audit_exchange_addresses.py > report.json
sha256sum report.json
