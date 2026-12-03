#!/usr/bin/env bash
set -eCuo pipefail
export PYTHONPATH="$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
sha256sum -c --quiet serve-source.sha256
sha256sum -c --quiet seek-source.sha256
sha256sum live-{seekable,split}.json > seek-live-pins.sha256
mapfile -t pins < <(cut -d' ' -f1 seek-live-pins.sha256)
"$py" audit_middle_seekable.py "${pins[@]}" > seek-report.json
"$py" audit_middle_seekable.py "${pins[@]}" | cmp - seek-report.json
cat seek-report.json
sha256sum seek-report.json
