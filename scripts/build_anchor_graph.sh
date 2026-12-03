#!/usr/bin/env bash
set -Ceuo pipefail
umask 077
export PYTHONPATH="$PWD:$ANCHOR:$PANEL:$PYTHONPATH"
site=$("$py" -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
g++ -std=c++17 -Wall -Wextra -Werror -O2 -shared -fPIC live_projection.cpp \
  -I"$site/nvidia/cuda_runtime/include" -I"$site/nvidia/cublas/include" \
  -I"$site/triton/backends/nvidia/include" -L/usr/lib/wsl/lib -L"$site/nvidia/cublas/lib" \
  -Wl,-rpath,/usr/lib/wsl/lib -Wl,-rpath,"$site/nvidia/cublas/lib" -l:libcuda.so.1 -l:libcublas.so.12 -o live.so
"$py" prepare_anchor_graph.py
OPENBLAS_NUM_THREADS=4 "$py" prepare_anchor_oracle.py
sha256sum live.so mid.cubin expected/index.json > deploy.sha256
