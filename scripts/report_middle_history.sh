#!/usr/bin/env bash
set -eCuo pipefail
export PYTHONPATH="$PWD:$FROZEN:$PYTHONPATH"
sha256sum -c --quiet source.sha256
sha256sum language-{lhl,hhh,lhh,hhl}.json > language-pins.sha256
mapfile -t pins < <(cut -d' ' -f1 language-pins.sha256)
"$py" audit_middle_history.py "${pins[@]}" > report.json
"$py" audit_middle_history.py "${pins[@]}" | cmp - report.json
cat report.json
sha256sum report.json
