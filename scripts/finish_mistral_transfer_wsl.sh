#!/usr/bin/env bash
# One CPU audit of an already running GPU service. Never relaunch a worker.
set -euo pipefail
set -C
if (( $# != 7 )); then echo 'usage: WORK AUDIT_SRC OUT ROOT PYTHON SCREEN PRODUCER_PID' >&2; exit 2; fi
work=$1; src=$2; out=$3; root=$4; py=$5; screen=$6; pid=$7
export PYTHONPATH="$src/src:$src/scripts" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
vroot=$("$py" -c 'import sys; print(sys.prefix)')
# Hold a kernel handle, not a stale PID file. No outcome is inferred from exit.
"$py" -c 'import os,select,sys
try: fd=os.pidfd_open(int(sys.argv[1]))
except ProcessLookupError: sys.exit(0)
p=select.poll();p.register(fd,select.POLLIN);p.poll();os.close(fd)' "$pid"
cd "$work"
sha256sum q4/result.json control/result.json fit/result.json > "$out/receipts.sha256"
pin=$(sha256sum "$out/receipts.sha256" | cut -c1-64)
systemd-run --user --quiet --scope -p MemoryMax=2G -p MemorySwapMax=0 -- \
  bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs "$root" --unshare-net \
    --ro-bind "$vroot" "$vroot" --ro-bind "$src" "$src" --ro-bind "$work" "$work" \
    --ro-bind "$screen" "$screen" --bind "$out" "$out" --chdir "$src" -- \
    /bin/bash -ec 'test ! -e "$1" || exit 92; shift; exec "$@"' _ \
    "$(dirname "$screen")/reserve.json" "$py" scripts/audit_mistral_transfer.py \
    "$work" "$screen" "$out/receipts.sha256" "$out/verified.json" "$pin"
sha256sum "$out/verified.json" "$out/receipts.sha256"
