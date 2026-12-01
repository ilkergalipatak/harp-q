#!/usr/bin/env bash
# Private offline CUDA build, then one no-swap operator replay; caller holds the GPU lock for run.
set -euo pipefail
[[ $# == 5 ]] || { echo 'build|run ROOT SRC NATIVE_STUDY FRESH_STUDY' >&2; exit 2; }
phase=$1; r=$2; src=$3; gn=$4; d=$5
if [[ $phase == build ]]; then
  mkdir "$d/build"
  docker run --rm --network=none --pull=never --entrypoint /bin/sh \
    -v "$src:/src:ro" -v "$r/anchor-native.TVRyO7/compiler-debs:/debs:ro" \
    -v "$r/anchor-allocate.LRK8uR/tools/cmake/data:/cmake:ro" -v "$d/build:/build" \
    sha256:ee4aa7089fa71510297b404e13e026c7adfffea997be05a34accfd0cdad9fd9b -ec '
      dpkg -i /debs/*.deb
      /cmake/bin/cmake -S /src -B /build -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=OFF \
        -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
        -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
      /cmake/bin/cmake --build /build --target harpq_granite_moe -j2'
  exit
fi
[[ $phase == run ]] || exit 2
exe="$d/build/native/cuda/harpq_granite_moe"; script="$src/scripts/granite_native_period.py"
cert="$gn/context32-v1/frame-cert-v1/frames.hqgf1"; pack="$gn/context32-v1/paired-native-v1/bundle"
cap="$gn/capture"; out="$d/run"; test ! -e "$out/period.json"
read -r pin _ < <(sha256sum "$exe")
systemd-run --user --quiet --scope -p MemoryMax=384M -p MemorySwapMax=0 -- \
  bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" \
    --ro-bind "$r/lib" "$r/lib" --ro-bind "$exe" "$exe" --ro-bind "$script" "$script" \
    --ro-bind "$cap/inventory.txt" "$cap/inventory.txt" --ro-bind "$cap/inputs.u16" "$cap/inputs.u16" \
    --ro-bind "$cap/routers.u16" "$cap/routers.u16" --ro-bind "$pack" "$pack" --ro-bind "$cert" "$cert" \
    --bind "$out" "$out" --chdir "$out" --tmpfs /tmp --setenv TMPDIR /tmp --setenv PYTHONPATH "" \
    /usr/bin/python3 "$script" "$exe" "$cap" "$pack" "$out" "$pin" --boundary-cert "$cert" --host 384
