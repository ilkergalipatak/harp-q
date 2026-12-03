#!/usr/bin/env bash
# Run at the immutable physical bank; the quotient uses only indexes and receipts.
set -eCuo pipefail
here=$(dirname "$(realpath "$0")")
export PYTHONPATH="$here:$PWD/online-lease.5elRAF:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
nice -n 19 python3 "$here/quote_protected_wire_limit.py" "$1" > "$here/wire-limit.json"
sha256sum "$here/wire-limit.json"
