#!/usr/bin/env bash
set -eCuo pipefail
sha256sum -c --quiet language-source.sha256
sha256sum language-{prior,split,dual}.json > language-pins.sha256
mapfile -t pins < <(cut -d' ' -f1 language-pins.sha256)
"$py" audit_middle_language.py "${pins[@]}" > language-summary.json
"$py" audit_middle_language.py "${pins[@]}" | cmp - language-summary.json
cat language-pins.sha256 language-summary.json
sha256sum language-summary.json
