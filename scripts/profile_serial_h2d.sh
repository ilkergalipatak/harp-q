#!/usr/bin/env bash
# Optional replay of the archived W6 one-slot control on its original 4090.
set -euo pipefail
if (( $# != 3 )); then echo 'usage: profile_serial_h2d.sh PACKET_STUDY EXTENT_STUDY NEW_ABSOLUTE_OUTPUT' >&2; exit 2; fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
out=$3; py=${PYTHON:-python3}
[[ $out == /* && ! -e $out ]]
umask 077
mkdir -- "$out"
export PYTHONPATH=src:scripts
"$py" scripts/audit_h2d_geometry.py --packet "$1" --extent "$2" \
    --out "$out/geometry.json" --packet-sizes "$out/sizes.txt"
g++-12 -std=c++17 -O2 -Wall -Wextra scripts/replay_serial_h2d.cpp -lcudart -o "$out/replay"
git rev-parse HEAD
nsys --version
g++-12 -dumpfullversion
snap() {
    nvidia-smi --query-gpu=name,driver_version,pstate,clocks.sm,clocks.mem,temperature.gpu,pcie.link.gen.current,pcie.link.width.current --format=csv
}
for i in 1 2 3; do
    clients=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    [[ -z $clients ]] || { echo "GPU is not idle; no replacement trial" >&2; exit 1; }
    tag="$out/trial-$i"
    snap > "$tag.before"
    nsys profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
        --capture-range-end=stop --output="$tag" "$out/replay" < "$out/sizes.txt" > "$tag.log" 2>&1
    snap > "$tag.after"
    grep -q 'validated H2D calls: 34304' "$tag.log"
    if [[ ! -s $tag.nsys-rep ]]; then
        /usr/lib/nsight-systems/host-linux-x64/QdstrmImporter -i "$tag.qdstrm" -o "$tag.nsys-rep" > "$tag.import.log" 2>&1
    fi
    nsys export --type sqlite --output="$tag.sqlite" "$tag.nsys-rep" > "$tag.export.log" 2>&1
done
"$py" scripts/audit_serial_h2d.py --packet "$1" --trials "$out" --out "$out/result.json"
sha256sum "$out/result.json"
