#!/usr/bin/env bash
# Offline disposable toolchain; fresh builds only. No GPU or model mount in compiler.
set -euo pipefail
[[ $# == 4 ]] || { echo 'SRC FRESH_STUDY COMPILER_DEBS CMAKE_DIR' >&2; exit 2; }
src=$1; d=$2; debs=$3; cmake=$4; phase=${HARPQ_GRANITE_PHASES:-OFF}
[[ $phase == ON || $phase == OFF ]] || exit 2
long=${HARPQ_GRANITE_CONTEXT64:-OFF}; [[ $long == ON || $long == OFF ]] || exit 2
compact=${HARPQ_GRANITE_COMPACT_CONTROL:-OFF}; [[ $compact == ON || $compact == OFF ]] || exit 2
target=${HARPQ_GRANITE_BUILD_TARGET:-harpq_granite_full}
[[ $target == harpq_granite_full || $target == harpq_granite_compact_witness ]] || exit 2
image=sha256:ee4aa7089fa71510297b404e13e026c7adfffea997be05a34accfd0cdad9fd9b
mkdir "$d/tight" "$d/wide" "$d/tight/build" "$d/wide/build"
docker run --rm --network=none --pull=never --entrypoint /bin/sh \
  -e "PHASE=$phase" -e "TARGET=$target" -e "LONG=$long" -e "COMPACT=$compact" \
  -v "$src:/src:ro" -v "$debs:/debs:ro" -v "$cmake:/cmake:ro" \
  -v "$d/tight/build:/tight" -v "$d/wide/build:/wide" "$image" -ec '
    dpkg -i /debs/*.deb
    g++-12 -std=c++17 -O2 -msse4.2 -I/src/native/src /src/scripts/granite_pair_control.cpp \
      -Wl,-l:libcrypto.so.3 -o /tight/pair-control
    if test "$COMPACT" = ON; then
      g++-12 -std=c++17 -O2 -msse4.2 -I/src/native/src /src/scripts/granite_compact_control.cpp \
        -Wl,-l:libcrypto.so.3 -o /tight/compact-control
    fi
    for budget in tight wide; do
      tight=OFF; if test "$budget" = tight; then tight=ON; fi
      /cmake/bin/cmake -S /src -B "/$budget" -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=OFF \
        -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
        -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
        -DHARPQ_GRANITE_CONTEXT32=ON -DHARPQ_GRANITE_ATTENTION32=ON -DHARPQ_GRANITE_CONTEXT64="$LONG" -DHARPQ_GRANITE_TIGHT_FULL="$tight" -DHARPQ_GRANITE_PHASES="$PHASE"
      /cmake/bin/cmake --build "/$budget" --target "$TARGET" -j2
    done'
