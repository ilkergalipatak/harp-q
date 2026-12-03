#!/usr/bin/env bash
set -eCuo pipefail
export OUT
OUT=$(dirname "$(realpath "$0")")
export PYTHONPATH="$OUT:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# The direct-read build and replays must not contend with the timed GPU request.
test -s "$OUT/draw.json"
(cd "$OUT" && sha256sum -c --quiet source.sha256 && sha256sum MISTRAL_TWO_ENDPOINT_UNION_PROTOCOL.md unionpkg/{middle_seekable,two_endpoint_union}.py build_two_endpoint_union.py check_two_endpoint_union.py launch_two_endpoint_union.sh > union-source.sha256)
systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" "$OUT/build_two_endpoint_union.py" > "$OUT/union-bank.json"
systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" "$OUT/check_two_endpoint_union.py" > "$OUT/union-report.json"
systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" "$OUT/check_two_endpoint_union.py" | cmp - "$OUT/union-report.json"
cat "$OUT/union-report.json"
