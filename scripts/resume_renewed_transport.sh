#!/usr/bin/env bash
# Single, explicit transport amendment; launch attached to a live Windows->WSL call.
set -euo pipefail
set -C
dest="$PWD"
parent="$(dirname "$dest")/renewed-qualification.tLDfNJ"
test "$(dirname "$parent")" = "$(dirname "$dest")" && test "$parent" != "$dest"
sourcepin() { test "$(sha256sum "$parent/$1" | cut -d' ' -f1)" = "$2"; }
sourcepin sweep.log e3929b23ace5e6a482d242edf11e91302a683f437d8ea82623ea4011c927bb32
sourcepin 1.base/scope.json a9fef5841ca543744856e2b323af06d422224dff45be3f95d875c6944f24ab48
sourcepin pair.0.json e60b1f21e848787e2d16a44cdcc610a60ce0177931071168ad30356252e488c7
test "$(cat "$parent/sweep.status")" = 1
sha256sum -c --quiet transport.sha256
"$py" -c 'import json,sys;from pathlib import Path;from transport_refusal import unscored_timeout
p=Path(sys.argv[1]);c=p/"1.base"
assert not (p/"1.serial").exists() and not (p/"pair.1.json").exists()
assert unscored_timeout(json.loads((c/"scope.json").read_bytes()),(p/"sweep.log").read_text(),{v.name for v in c.iterdir()})' "$parent"
(cd "$parent" && sha256sum -c --quiet sweep.sha256 && sha256sum -c --quiet renewed.sha256)
for f in sweep.sha256 renewed.sha256 sweep_renewed_endpoints.sh qualify_renewed_pair.sh qualify_renewed_endpoint.py renewed_endpoints.py; do
    test ! -e "$f"; cp -- "$parent/$f" "$f"
done
for f in pair.0.json 0.base 0.serial 0.early; do ln -s "$parent/$f" "$f"; done
echo $$ > connected.pid
set +e
bash sweep_renewed_endpoints.sh run
rc=$?
echo "$rc" > connected.status
exit "$rc"
