#!/usr/bin/env bash
# From the same physical bank environment. No GPU, new examples, or quality scores.
set -eCuo pipefail
base=$(realpath "$1")
here=$(dirname "$(realpath "$0")")
export PYTHONPATH="$here:$base:$PWD/online-lease.5elRAF:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
sha256sum -c --quiet "$base/source.sha256" "$here/seek-source.sha256"
"$py" "$here/audit_protected_jit_pair.py" "$base" "$2" "$3" > "$here/summary.json"
sha256sum "$here/summary.json"
cat "$here/summary.json"
