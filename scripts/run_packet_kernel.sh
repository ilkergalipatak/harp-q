#!/usr/bin/env bash
# One matched source tree; no root, clock locking, model downloads, or edits to weights.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src:$PWD/scripts" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
umask 077
if [[ $# == 9 && $1 == inner ]]; then
  py=$2; dir=$3; shift 3
  export CUDA_MPS_PIPE_DIRECTORY="$dir/pipe" CUDA_MPS_LOG_DIRECTORY="$dir/logs" CUDA_MPS_PINNED_DEVICE_MEM_LIMIT='0=2560M'
  mkdir -- "$dir/pipe" "$dir/logs"; nvidia-cuda-mps-control -d
  trap 'echo quit | nvidia-cuda-mps-control' EXIT
  "$py" scripts/check_packet_kernel.py worker "$dir" --host "$1" --study clock --arm "$2" --library "$3" \
    --index "$4" --seal "$5" --prior "$6"
  exit
fi
if [[ $# != 5 ]]; then echo 'usage: run_packet_kernel.sh PYTHON ROW_INDEX SEALED_HEAD PRIOR_REINVEST_PANEL NEW_OUTPUT' >&2; exit 2; fi
py=$1; index=$2; seal=$3; prior=$4; out=$(realpath -m -- "$5")
mkdir -- "$out"
idle() { test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; }
idle
git rev-parse HEAD >"$out/source"
nvcc --version >"$out/toolkit"; nsys --version >"$out/nsys"; nvidia-smi -q >"$out/before"
make test smoke golden-check PYTHON="$py" >"$out/python.log" 2>&1
for arm in generic canonical; do
  enabled=OFF; if [[ $arm == canonical ]]; then enabled=ON; fi
  cmake -S . -B "$out/$arm" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
    -DCMAKE_CUDA_ARCHITECTURES=89 -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON \
    -DHARPQ_SCALE_TABLE=ON -DHARPQ_FAST_EAGER_SHA=ON -DHARPQ_PARALLEL_EXTENT_AUTH=ON \
    -DHARPQ_CANONICAL_PACKET="$enabled" -DPython3_EXECUTABLE="$py" >"$out/$arm-config.log" 2>&1
  cmake --build "$out/$arm" --parallel 4 >"$out/$arm-build.log" 2>&1
  idle; ctest --test-dir "$out/$arm" --output-on-failure >"$out/$arm-tests.log" 2>&1
  if grep -E 'Not Run|\(Skipped\)' "$out/$arm-tests.log"; then exit 1; fi
done
for pair in device4 clock2 clock4; do
  host=${pair: -1}; study=${pair%?}; i=0
  for arm in generic canonical canonical generic; do
    dir="$out/$pair-$i"; mkdir -- "$dir"; idle
    lib="$out/$arm/native/cuda/libharpq_torch_projection.so"
    if [[ $study == clock ]]; then
      systemd-run --user --wait --collect --pipe --expand-environment=no -p "MemoryMax=${host}G" -p MemorySwapMax=0 \
        --working-directory="$PWD" bash "$PWD/scripts/run_packet_kernel.sh" inner "$py" "$dir" "$host" "$arm" \
        "$lib" "$index" "$seal" "$prior"
    else
      nsys profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
        --capture-range-end=stop -o "$dir/capture" "$py" scripts/check_packet_kernel.py worker "$dir" \
        --host "$host" --study device --arm "$arm" --library "$lib" --index "$index" --seal "$seal" \
        --prior "$prior" >"$dir/profile.log" 2>&1
      report=$("$py" scripts/export_w4_trace.py "$dir")
      nsys export --type sqlite --output "$dir/trace.sqlite" "$report" >"$dir/export.log" 2>&1
      "$py" -c "from check_packet_kernel import device; from pathlib import Path; import sys; print(device(Path(sys.argv[1]),sys.argv[2]=='canonical'))" "$dir/trace.sqlite" "$arm"
    fi
    i=$((i+1))
  done
done
"$py" scripts/check_packet_kernel.py audit "$out"
sha256sum "$out/audit.json"
