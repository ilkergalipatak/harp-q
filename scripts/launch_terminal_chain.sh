#!/usr/bin/env bash
set -euo pipefail
cd "${TP:?}"
test "${CUDA_VISIBLE_DEVICES:?}" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
(cd "$DL" && sha256sum -c --quiet execution.sha256)
printf '%s  %s\n' 1bc0745b1900ef4ecd6e7f37777e371310332520890b8bd471df9c30318fac5a "$DL/report.json" \
 352730490bd40024396c88750775eb90602adfe7a0a8afc0c10ff897b5600b45 "$DL/external/report.json" \
 606bb6e49bb27fb66ace5875ab47bd1f15a5aa15bc16c416dc4f28fa142b45a5 "$DL/tail-states.json" | sha256sum -c --status
export THIN_HOST_MIB=1536 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE HARP_EXCHANGE_GUARDED=1
set -C
case "${1:-normal}" in
  normal) worker=observe_terminal_chain.py ;;
  readback) worker=observe_terminal_readback.py ;;
  *) exit 2 ;;
esac
sha256sum launch_terminal_chain.sh observe_terminal_chain.py terminal_chain.py "$worker" > execution.sha256
mkdir -m 700 profile
cd profile
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used --format=csv,noheader,nounits -lms 100 > board.csv &
mon=$!
trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
systemd-run --user --scope --quiet -p MemoryHigh=1472M -p MemoryMax=1536M -p MemorySwapMax=0 \
  -- "$py" "$RC/reclaim_scope.py" "$py" -u "$TP/$worker"
