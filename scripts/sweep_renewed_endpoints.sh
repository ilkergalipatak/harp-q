#!/usr/bin/env bash
# Follow the registered fixed input order once; stop immediately on any worker or audit refusal.
set -euo pipefail
export CQ="$PWD" CL="$(dirname "$PWD")" OX="$(dirname "$(dirname "$PWD")")"
export QP="$CL/qualify.4ZqV4N"
export PYTHONPATH="$CQ:$QO:$QP:$CL:$OX:$PC:$PYTHONPATH"
set -C
sha256sum -c --quiet sweep.sha256
sha256sum -c --quiet renewed.sha256
test "$(sha256sum pair.0.json | cut -d' ' -f1)" = e60b1f21e848787e2d16a44cdcc610a60ce0177931071168ad30356252e488c7
audit() {
    "$py" -c 'import json;from pathlib import Path;from qualify_renewed_endpoint import join;from renewed_endpoints import inventory
rows=[join(b) for b in range(8)]
for b,r in enumerate(rows): assert json.loads(Path(f"pair.{b}.json").read_bytes())==json.loads(json.dumps(r))
print(json.dumps(inventory(rows),sort_keys=True))'
}
case "$1" in
 run)
    "$py" qualify_renewed_endpoint.py join 0 | cmp pair.0.json -
    for b in 1 2 3 4 5 6 7; do
        bash qualify_renewed_pair.sh "$b"
        sha256sum "pair.$b.json"
    done
    audit > all-pairs.json; audit | cmp all-pairs.json - ;;
 replay) audit | cmp all-pairs.json - ;;
 *) exit 2 ;;
esac
