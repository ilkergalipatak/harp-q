#!/usr/bin/env bash
set -eCuo pipefail
export OUT
OUT=$(dirname "$(realpath "$0")")
export PYTHONPATH="$OUT:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
case "$1" in
 price)
    for p in build-source serve-source seek-source; do sha256sum -c --quiet "$p.sha256"; done
    "$py" "$OUT/price_online_lease.py" > "$OUT/quote.json"
    "$py" "$OUT/price_online_lease.py" | cmp - "$OUT/quote.json"
    "$py" -c 'import os,json;from pathlib import Path;q=json.loads((Path(os.environ["OUT"])/"quote.json").read_bytes());print({k:v for k,v in q.items() if k!="slots"})'
    ;;
 run)
    for p in build-source serve-source seek-source; do sha256sum -c --quiet "$p.sha256"; done
    (cd "$OUT" && sha256sum MISTRAL_ONLINE_LEASE_PROTOCOL.md online_middle_lease.py price_online_lease.py run_online_lease.py drive_online_lease.py audit_online_lease.py launch_online_lease.sh quote.json > source.sha256)
    "$py" "$OUT/drive_online_lease.py"
    ;;
 report)
    (cd "$OUT" && sha256sum -c --quiet source.sha256)
    "$py" "$OUT/audit_online_lease.py" > "$OUT/report.json"
    "$py" "$OUT/audit_online_lease.py" | cmp - "$OUT/report.json"
    cat "$OUT/report.json"
    ;;
 *) exit 2;;
esac
