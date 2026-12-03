#!/usr/bin/env bash
set -eCuo pipefail
export PYTHONPATH="$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
sha256sum -c --quiet build-source.sha256
sha256sum -c --quiet serve-source.sha256
sha256sum live-{split,flat}.json > live-pins.sha256
mapfile -t pins < <(cut -d' ' -f1 live-pins.sha256)
"$py" audit_middle_physical.py "${pins[@]}" > report.json
"$py" audit_middle_physical.py "${pins[@]}" | cmp - report.json
cat report.json
sha256sum report.json
