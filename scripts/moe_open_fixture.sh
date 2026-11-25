#!/usr/bin/env bash
# Fully offline diagnostic on an existing, reduced block; no performance timing.
set -euo pipefail
if (( $# != 4 )); then echo 'usage: moe_open_fixture.sh OLD_FIXTURE OLD_TRACE_LIB DEMAND_LIB NEW_DIR' >&2; exit 2; fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
py=${PYTHON:-python3}
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
receipt=ed05c9d39e714d2ee746e56d34ffa66daf80ee4c7e281d3503422cbd8b812e13
umask 077
mkdir -- "$4"
# Recompute the previous independent dense/original/stream reference; do not mutate it.
"$py" scripts/audit_mixtral_block.py --kind fixture --library "$2" --receipt-sha "$receipt" --package "$1/package" \
  --stream "$1/stream" --oracle "$1/oracle" --original "$1/original" --output "$4/prior.json"
cmp "$4/prior.json" "$1/audit.json"
cp -R -- "$1/package" "$4/package"
pin=$("$py" scripts/seal_moe_demand.py "$4/package" --receipt-sha "$receipt")
for mode in extent demand; do
  extra=()
  if [[ $mode == demand ]]; then extra=(--demand-set-sha256 "$pin"); fi
  strace -f -qq -yy -s 0 --status=successful -e trace=pread64,read,readv,preadv,preadv2,mmap -o "$4/$mode.strace" \
    "$py" scripts/run_mixtral_block.py stream --kind fixture --package "$4/package" --receipt-sha "$receipt" \
    --library "$3" --opening "$mode" "${extra[@]}" --out "$4/$mode"
done
"$py" scripts/audit_moe_open.py --reference "$1" --root "$4" --pin "$pin" --receipt-sha "$receipt" --library "$3"
"$py" scripts/check_expert_integrity.py --packages "$4/package" --library "$3" --work "$4/negative" \
  --block-receipt "$receipt" --demand-set "$pin"
sha256sum "$4/audit.json" "$4/negative/report.json"
