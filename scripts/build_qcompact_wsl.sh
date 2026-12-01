#!/usr/bin/env bash
# Reuse the scoped, offline Ubuntu 24.04 CUDA 12.9 environment. No host installs.
set -eu
study=$1
debs=$2
cmakedir=$3
target=${4:-harpq_anchor_fused}
case "$target" in harpq_anchor_fused|harpq_marian_unpack|harpq_mistral_cell_fused|harpq_mc1_band_gemv|harpq_gate_table) ;; *) exit 2;; esac
mkdir "$study/build"
docker run --rm --pull=never --network=none --entrypoint /bin/sh \
  -e "TARGET=$target" -v "$study/src:/src:ro" -v "$study/build:/build" -v "$debs:/debs:ro" -v "$cmakedir:/cmake:ro" \
  vllm/vllm-openai:v0.21.0-cu129-ubuntu2404 -ec '
dpkg -i /debs/*.deb
/cmake/bin/cmake -S /src -B /build -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
/cmake/bin/cmake --build /build --target "$TARGET" -j2'
