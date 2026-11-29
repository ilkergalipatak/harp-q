#!/usr/bin/env bash
# Same Release/sm89 objects as the sealed WSL bridge; omit only the trace object and --wrap.
set -euo pipefail
r=${1:?existing WSL preflight root}
out=${2:?new shared-library path}
[[ ! -e "$out" ]]
cd "$r/build"
grep -qx 'HARPQ_TRACE_PACK_SUBMITS:BOOL=ON' CMakeCache.txt
grep -qx 'HARPQ_ENABLE_CACHE_DIAGNOSTICS:BOOL=OFF' CMakeCache.txt
grep -qx 'CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=89' CMakeCache.txt
grep -qx 'HARPQ_ENABLE_CUDA:STRING=ON' CMakeCache.txt
grep -qx 'CMAKE_BUILD_TYPE:STRING=Release' CMakeCache.txt
g++ -shared -Wl,-z,defs -Wl,-soname,libharpq_torch_projection.so -o "$out" \
  native/cuda/CMakeFiles/harpq_torch_projection.dir/__/src/torch_projection_bridge.cpp.o \
  native/cuda/libharpq_cached_chunk_session.a /usr/lib/wsl/lib/libcuda.so.1 \
  native/cuda/libharpq_device_finite.a native/libharpq_container.a \
  native/cuda/libharpq_cuda_direct_packet_io.a native/cuda/libharpq_cuda_packet_ring.a \
  native/libharpq_direct_packet_io.a native/libharpq_packet_io.a "$r/lib/liburing.so.2" \
  native/cuda/libharpq_progressive_gemv.a "$r/lib/libcudart.so.12" native/libharpq_native.a \
  /usr/lib/x86_64-linux-gnu/libcrypto.so.3 -lrt -lpthread -ldl
symbols=$(nm -D "$out")
[[ "$symbols" != *'__wrap_io_uring_submit'* && "$symbols" == *' U io_uring_submit'* ]]
sha256sum "$out"
