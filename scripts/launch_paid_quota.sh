#!/usr/bin/env bash
set -eCuo pipefail
export OUT
OUT=$(dirname "$(realpath "$0")")
cd ..
export PYTHONPATH="$OUT:$PWD:$PWD/..:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(cd "$OUT" && sha256sum MISTRAL_PAID_QUOTA_PROTOCOL.md paid_quota.py screen_paid_quota.py launch_paid_quota.sh > policy-source.sha256)
"$py" "$OUT/screen_paid_quota.py" fit > "$OUT/fit.json"
pin=$(sha256sum "$OUT/fit.json" | cut -d' ' -f1)
"$py" "$OUT/screen_paid_quota.py" audit "$pin" > "$OUT/policy-report.json"
"$py" "$OUT/screen_paid_quota.py" audit "$pin" | cmp - "$OUT/policy-report.json"
cat "$OUT/policy-report.json"
