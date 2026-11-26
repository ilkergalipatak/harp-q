#!/usr/bin/env bash
# Linux only. Never change GPU clocks, replace an existing dataset, or download a dependency.
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
wide=OFF; lane_table=OFF; audit_args=()
if [[ $# == 4 && $4 == --wide ]]; then wide=ON; audit_args=(--wide)
elif [[ $# == 4 && $4 == --lane-table ]]; then wide=ON; lane_table=ON; audit_args=(--lane-table)
elif [[ $# != 3 ]]; then
    echo 'usage: run_resident_w4.sh LLAMA_STUDY PYTHON NEW_EVIDENCE_DIRECTORY [--wide|--lane-table]' >&2; exit 2
fi
llama=$(realpath -e -- "$1"); py=$(realpath -s -- "$2"); out=$(realpath -m -- "$3")
test -x "$py"; mkdir -- "$out"
vendor=$llama/llama; bin=$llama/llama-build/bin; src=$PWD
export PYTHONPATH="$src/src:$src/scripts" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LC_ALL=C
idle() { test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; }
idle
test "$(git -C "$vendor" rev-parse HEAD)" = 4762ad7316dcdec20016ab5985fb46a27902204d
test -z "$(git -C "$vendor" status --porcelain --untracked-files=no)"
test -z "$(git status --porcelain --untracked-files=no)"
grep -qx 'CMAKE_BUILD_TYPE:STRING=Release' "$llama/llama-build/CMakeCache.txt"
grep -q '^CMAKE_CUDA_ARCHITECTURES:[^=]*=89$' "$llama/llama-build/CMakeCache.txt"
grep -qx 'GGML_CUDA_GRAPHS:BOOL=ON' "$llama/llama-build/CMakeCache.txt"
git rev-parse HEAD >"$out/source"
nsys --version >"$out/nsys-version"; nvcc --version >"$out/nvcc-version"; g++-12 --version >"$out/compiler"
nvidia-smi -q >"$out/device-before"
sha256sum "$bin/libggml-cuda.so" "$bin/libggml-base.so" "$bin/libggml-cpu.so" "$bin/libggml.so" >"$out/libraries.sha256"
cmake -S . -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING="$wide" -DHARPQ_WIDE_RESIDENT_W4="$wide" \
    -DPython3_EXECUTABLE="$py" -DHARPQ_RESIDENT_LANE_TABLE="$lane_table" \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
    -DCMAKE_CUDA_ARCHITECTURES=89 -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON >"$out/configure.log" 2>&1
if [[ $wide == ON ]]; then
    cmake --build "$out/build" --parallel 4 >"$out/build.log" 2>&1
    idle; ctest --test-dir "$out/build" --output-on-failure >"$out/ctest.log" 2>&1
    if grep -Eq 'Not Run|\(Skipped\)' "$out/ctest.log"; then exit 1; fi
else
    cmake --build "$out/build" --target harpq_progressive_gemv --parallel 2 >"$out/build.log" 2>&1
fi
g++-12 -std=c++17 -O3 -Wall -Wextra -Werror scripts/resident_w4_bench.cpp -I native/include \
    -I "$vendor/ggml/include" "$out/build/native/cuda/libharpq_progressive_gemv.a" "$out/build/native/libharpq_native.a" \
    -L "$bin" -Wl,-rpath,"$bin" -lggml-cuda -lggml-base -lcudart -lnvidia-ml -lnvToolsExt -o "$out/bench" \
    >"$out/link.log" 2>&1
ldd "$out/bench" >"$out/linked"; sha256sum "$out/bench" >"$out/bench.sha256"
grep -F "libggml-cuda.so => $bin/libggml-cuda.so " "$out/linked" >/dev/null
grep -F "libggml-base.so => $bin/libggml-base.so " "$out/linked" >/dev/null
make test smoke golden-check PYTHON="$py" >"$out/python.log" 2>&1
for spec in '4096 4096 2f78a3b6f7855976c0b20419217f6a9add06caaf73428673848416bcc890291c' \
            '14336 4096 d64a894f3800be841b8ffede1cfbad20aea2845cebf983f9b3505c9369b33a7b' \
            '4096 14336 bc5eda30b241dd754a16b16db4648266837665c5a56c7c36f018600e53f9ec05'; do
    read -r rows cols pin <<<"$spec"; d="$out/${rows}x${cols}"; mkdir -- "$d"
    "$py" -m harpq.resident_w4 "$d/fixture" "$rows" "$cols"
    actual=$(sha256sum "$d/fixture/receipt.json"); test "${actual%% *}" = "$pin"
    idle; "$out/bench" "$d/fixture" "$rows" "$cols" plain >"$d/plain.log" 2>"$d/plain.err"
    idle; nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
        --capture-range=cudaProfilerApi --capture-range-end=stop -o "$d/capture" \
        "$out/bench" "$d/fixture" "$rows" "$cols" trace >"$d/trace.log" 2>"$d/trace.err"
    report=$("$py" scripts/export_w4_trace.py "$d")
    test -s "$report"; nsys export --type sqlite --output "$d/trace.sqlite" "$report" >"$d/export.log" 2>&1
done
nvidia-smi -q >"$out/device-after"; sha256sum -c "$out/libraries.sha256" >"$out/verified-libraries"
"$py" scripts/audit_resident_w4.py "$out" "$out/audit.json" "${audit_args[@]}"; sha256sum "$out/audit.json"
