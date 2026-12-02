#!/usr/bin/env bash
# Full original shards are visible only to the offline builder.
set -euo pipefail
umask 077
phase=$1; r=$2; d=$3; s="$d/src"; py="$r/model-venv/bin/python"; bank="$d/bank"
model="$r/dense-mistral-goal.4mPGTo/model"; pack="$r/mistral-anchor.XdKuDc/packs"
original="$r/mistral-ffn-floor-v1"; shared="$r/anchor-native.TVRyO7/shared"; crc="$r/e6-clock.lqHZpI/libharpq_clock.so"
srcs=("$s" "$r/model-venv" "$r/lib" "$crc"); gib=4
case "$phase" in
kernel|kernel-wide|kernel-v4-role)
    # Existing, immutable offline toolchain. Install compiler debs only in the disposable build container.
    if [[ $phase == kernel-v4-role ]];then mkdir "$d/reuse-role-build"; d="$d/reuse-role-build";fi
    mkdir "$d/native"
    targets='harpq_w2_first harpq_w2_exception';lib=harpq_w2_first
    if [[ $phase == kernel-wide ]];then targets=harpq_wide_live;lib=harpq_wide_live;fi
    if [[ $phase == kernel-v4-role ]];then targets=harpq_v4_role;lib=harpq_v4_role;fi
    docker run --rm --network=none --pull=never --entrypoint /bin/sh -e HARPQ_TARGETS="$targets" \
      -v "$s:/src:ro" -v "$r/anchor-native.TVRyO7/compiler-debs:/debs:ro" \
      -v "$r/anchor-allocate.LRK8uR/tools/cmake/data:/cmake:ro" -v "$d/native:/build" \
      sha256:ee4aa7089fa71510297b404e13e026c7adfffea997be05a34accfd0cdad9fd9b -ec '
        dpkg -i /debs/*.deb
        /cmake/bin/cmake -S /src -B /build -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=OFF \
          -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
          -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
        /cmake/bin/cmake --build /build --target $HARPQ_TARGETS -j2'
    sha256sum "$d/native/native/cuda/lib$lib.so";exit;;
build)
    out="$bank";srcs+=("$model"/model-0000{1,2}-of-00002.safetensors)
    args=(scripts/build_w2_first.py "$model" "$crc" "$out");;
sparse-build)
    out="$d/side";srcs+=("$model"/model-0000{1,2}-of-00002.safetensors)
    args=(scripts/build_w2_sparse.py "$model" "$out");;
quality|hybrid|sparse|split)
    out="$d/$phase";srcs+=("$original/inputs.i64" "$shared" "$pack/manifest.json" "$bank/manifest.json")
    if [[ $phase != hybrid ]]; then srcs+=("$bank"); else
      for f in "$bank"/*.{s0,s1,g0,g1}; do srcs+=("$f"); done
    fi
    while read -r f; do srcs+=("$pack/$f"); done < <("$py" -c '
import sys,json
for n in json.load(open(sys.argv[1]))["matrices"]:
 if ".self_attn." in n:
  for j in range(4): print(f"{n}.{j}")' "$pack/manifest.json")
    args=(scripts/score_w2_first.py "$original/inputs.i64" "$pack" "$shared" "$crc" "$bank/manifest.json" "$out" "$4")
    if [[ $phase == hybrid ]]; then args+=(--hybrid); fi
    if [[ $phase == sparse || $phase == split ]]; then
      if [[ $phase == split ]]; then srcs+=("$d/side/manifest.json" "$d/side"/*.top); else srcs+=("$d/side"); fi
      args[0]=scripts/score_w2_sparse.py;args+=("$d/side" "$5")
      if [[ $phase == split ]]; then args+=(--split); fi
    fi;;
exception-witness)
    out="$d/exception-witness";gib=2;b1="$d/native/native/cuda/libharpq_w2_first.so";corr="$d/native/native/cuda/libharpq_w2_exception.so"
    srcs+=("$bank/manifest.json" "$d/side/manifest.json" "$b1" "$corr")
    for layer in 0 1 31; do
      n="model.layers.$layer.mlp.down_proj";srcs+=("$d/side/$n.top")
      for tag in s0 s1 g0 t1; do srcs+=("$bank/$n.$tag"); done
    done
    args=(scripts/witness_w2_exception.py "$bank" "$d/side" "$b1" "$corr" "$crc" "$out");;
witness)
    out="$d/witness";gib=2;b1="$d/native/native/cuda/libharpq_w2_first.so"
    srcs+=("$bank/manifest.json" "$b1")
    for proj in gate_proj up_proj down_proj; do
      for tag in s0 s1 g0 g1 t1 t2 t3; do srcs+=("$bank/model.layers.0.mlp.$proj.$tag"); done
    done
    args=(scripts/witness_w2_first.py "$bank" "$b1" "$crc" "$out");;
native|exception)
    arm=$4; row=$5; gib=$6
    [[ $arm == t4 || $arm == g2 || $arm == s4 ]] && [[ $row == 0 || $row == 32 ]] && [[ $gib == 2 || $gib == 4 ]] || exit 2
    out="$d/$phase-$arm-$row-$gib";kernel="$r/qcompact.V3blrA/build/native/cuda/libharpq_anchor_fused.so"
    b1="$d/native/native/cuda/libharpq_w2_first.so";index="$r/qlayer.cxf0UF/rows.sha"
    srcs+=("$bank/manifest.json" "$pack/manifest.json" "$shared" "$original/inputs.i64" "$kernel" "$b1" "$index")
    while IFS= read -r path; do srcs+=("$path"); done < <("$py" -c '
import json,sys
from pathlib import Path
p,b,arm=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
for n in json.load(open(p/"manifest.json"))["matrices"]:
 if ".mlp." in n:
  for tag in {"t4":("g0","t1"),"s4":("s0","s1"),"g2":("g0",)}[arm]: print(b/(n+"."+tag))
 else:
  for j in range(4): print(p/f"{n}.{j}")' "$pack" "$bank" "$arm")
    args=(scripts/native_w2_first.py "$arm" "$row" "$gib" "$original/inputs.i64" "$pack" "$shared" "$index" "$crc" "$kernel" "$b1" "$bank" "$out")
    if [[ $phase == exception ]]; then
      correction="$d/native/native/cuda/libharpq_w2_exception.so";srcs+=("$correction" "$d/side/manifest.json" "$d/side"/*.mlp.down_proj.top)
      args+=(--side "$d/side" --correction "$correction")
    fi;;
*) exit 2;;
esac
mkdir -m700 "$out" "$out/tmp"
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out/tmp"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8 CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --unshare-net)
for p in "${srcs[@]}"; do fs+=(--ro-bind "$p" "$p"); done
fs+=(--bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
systemd-run --user --quiet --scope -p MemoryMax="${gib}G" -p MemorySwapMax=0 -- \
  bwrap "${fs[@]}" --chdir "$s" -- "$py" -u "${args[@]}"
