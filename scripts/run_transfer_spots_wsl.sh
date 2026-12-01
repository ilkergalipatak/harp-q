#!/usr/bin/env bash
# Follow the completed primary audit irrespective of its scientific verdict.
set -euo pipefail
set -C
if (( $# != 18 )); then echo 'usage: LIVE SRC REFS PRIMARY AUDIT_PID WSL_ROOT PYTHON ORIGINAL DOWN SWAP LANG SHARED KERNEL CRC GATE PRIOR SCREEN INPUTS' >&2; exit 2; fi
live=$1; src=$2; refs=$3; primary=$4; pid=$5; root=$6; py=$7; original=$8; down=$9
swap=${10}; lang=${11}; shared=${12}; kernel=${13}; crc=${14}; gate=${15}; prior=${16}; screen=${17}; inputs=${18}
export PYTHONPATH="$src/src:$src/scripts" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$src"
"$py" -c 'import os,select,sys
try: fd=os.pidfd_open(int(sys.argv[1]))
except ProcessLookupError: sys.exit(0)
p=select.poll();p.register(fd,select.POLLIN);p.poll();os.close(fd)' "$pid"
test -s "$primary"; test -s "$refs/fit/result.json"
primary_sha=$(sha256sum "$primary" | cut -c1-64)
"$py" -u scripts/run_mistral_gate_history.py "$live" "$root" "$original" "$down" "$swap" "$lang" \
  "$shared" "$kernel" "$crc" "$gate" "$prior" "$inputs" --view transfer
(cd "$live"; sha256sum r{00,63}-{control,fit}/{scope-start,scope-end,result}.json >receipts.sha256)
pin=$(sha256sum "$live/receipts.sha256" | cut -c1-64)
vroot=$("$py" -c 'import sys; print(sys.prefix)')
args=(--ro-bind / / --dev /dev --proc /proc --tmpfs "$root" --unshare-net)
for p in "$vroot" "$src" "$refs" "$primary" "$screen"; do args+=(--ro-bind "$p" "$p"); done
CUDA_VISIBLE_DEVICES='' bwrap "${args[@]}" --bind "$live" "$live" --chdir "$src" -- \
  /bin/bash -ec 'test ! -e "$1" || exit 92; shift; exec "$@"' _ "$(dirname "$screen")/reserve.json" \
  "$py" scripts/audit_mistral_transfer_physical.py "$live" "$refs" "$screen" "$primary" \
  "$live/verified.json" "$primary_sha" "$pin"
sha256sum "$live/verified.json" "$live/receipts.sha256"
