#!/usr/bin/env bash
set -eCuo pipefail
export OUT
OUT=$(dirname "$(realpath "$0")")
export PYTHONPATH="$OUT:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
# This CPU-only library does not use NVCC or its CUDA host compiler.
compiler=$(command -v "${CXX:-c++}") || { echo "C++17 host compiler not found" >&2; exit 2; }
"$compiler" --version
(cd "$OUT" && sha256sum -c --quiet profile-source.sha256 && sha256sum MISTRAL_RANS_LOOKUP_PROTOCOL.md anchor_rans{,_lut}.cpp anchor_rans_lookup_test.cpp compare_online_rans.py launch_host_rans.sh > host-rans-source.sha256)
test ! -e "$OUT/rans-lookup-test"
test ! -e "$OUT/rans-pair.so"
"$compiler" --version > "$OUT/rans-host-compiler.txt"
"$compiler" -std=c++17 -O3 "$OUT"/anchor_rans{,_lut}.cpp "$OUT/anchor_rans_lookup_test.cpp" -o "$OUT/rans-lookup-test"
"$OUT/rans-lookup-test" > "$OUT/rans-native-test.txt"
"$compiler" -std=c++17 -O3 -fPIC -shared "$OUT"/anchor_rans{,_lut}.cpp -o "$OUT/rans-pair.so"
systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" "$OUT/compare_online_rans.py" > "$OUT/rans-report.json"
cat "$OUT/rans-report.json"
