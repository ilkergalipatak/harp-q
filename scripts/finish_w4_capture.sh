#!/usr/bin/env bash
# Recover this interrupted registered panel: keep square timings, run only the two unmeasured shapes.
set -euo pipefail
umask 077
if (( $# != 5 )); then echo 'usage: finish_w4_capture.sh FROZEN_SRC STUDY FIRST_IMPORT NEW_DIR PYTHON' >&2; exit 2; fi
helper=$(realpath -e -- "$(dirname -- "$0")/export_w4_trace.py")
src=$(realpath -e -- "$1"); study=$(realpath -e -- "$2"); first=$(realpath -e -- "$3")
out=$(realpath -m -- "$4"); py=$(realpath -s -- "$5")
mkdir -- "$out"; exec >"$out/job.log" 2>&1; cd -- "$src"
export PYTHONPATH="$src/src:$src/scripts" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LC_ALL=C
test "$(git rev-parse HEAD)" = 2ff7a296e3f1a30d9de607e986a511565474977a
test -z "$(git status --porcelain --untracked-files=no)"
sha256sum -c "$study/bench.sha256"; sha256sum -c "$study/libraries.sha256"
# The first external import updated telemetry in its input. Both hashes are retained.
test "$(awk 'NR==1 {print $1}' "$first/input.sha256")" = 60b3d405564e21ee242c0eed6feca28898e8e908d7115d583d107c4ef367bc5e
tail -n +2 "$first/input.sha256" | sha256sum -c -
echo "8b5af141900357a016beeda91cdee41d6a8b022493ac9450b80ea1ace71d3180  $study/4096x4096/capture.qdstrm" | sha256sum -c -
cmp "$first/plain.log" "$study/4096x4096/plain.log"; cmp "$first/trace.log" "$study/4096x4096/trace.log"
for d in 4096x4096 square-independent; do mkdir "$out/$d"; cp "$first/plain.log" "$first/trace.log" "$out/$d/"; done
cp "$first/trace.sqlite" "$out/4096x4096/"; nsys export --type sqlite --output "$out/square-independent/trace.sqlite" \
    "$first/mutation-test/roundtrip.nsys-rep" >"$out/square-independent/export.log" 2>&1
idle() { test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; }
for spec in '14336 4096 d64a894f3800be841b8ffede1cfbad20aea2845cebf983f9b3505c9369b33a7b' \
            '4096 14336 bc5eda30b241dd754a16b16db4648266837665c5a56c7c36f018600e53f9ec05'; do
    read -r rows cols pin <<<"$spec"; d="$out/${rows}x${cols}"; mkdir "$d"
    "$py" -m harpq.resident_w4 "$d/fixture" "$rows" "$cols"
    echo "$pin  $d/fixture/receipt.json" | sha256sum -c -
    idle; "$study/bench" "$d/fixture" "$rows" "$cols" plain >"$d/plain.log" 2>"$d/plain.err"
    idle; nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
        --capture-range=cudaProfilerApi --capture-range-end=stop -o "$d/capture" \
        "$study/bench" "$d/fixture" "$rows" "$cols" trace >"$d/trace.log" 2>"$d/trace.err"
    report=$("$py" "$helper" "$d")
    nsys export --type sqlite --output "$d/trace.sqlite" "$report" >"$d/export.log" 2>&1
done
nvidia-smi -q >"$out/device-after"; sha256sum -c "$study/libraries.sha256"
"$py" -c 'from audit_resident_w4 import shape
from pathlib import Path
import sys
p=Path(sys.argv[1]);a,b=(shape(p/name,4096,4096) for name in ("4096x4096","square-independent"))
if any(a[k]!=b[k] for k in ("result","trace","plain")):raise ValueError("independent square imports disagree")
print("Both square imports give the same individual kernel durations, clocks and decisions")' "$out"
"$py" scripts/audit_resident_w4.py "$out" "$out/audit.json"; sha256sum "$out/audit.json"
