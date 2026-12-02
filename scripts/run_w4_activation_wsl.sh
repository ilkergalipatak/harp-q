#!/usr/bin/env bash
set -euo pipefail
umask 077
phase=$1; r=$2; d=$3; s="$d/src"; py="$r/model-venv/bin/python"
b="$r/mistral-w2-first-v1"; pack="$r/mistral-anchor.XdKuDc/packs"; shared="$r/anchor-native.TVRyO7/shared"
model="$r/dense-mistral-goal.4mPGTo/model"; crc="$r/e6-clock.lqHZpI/libharpq_clock.so"
fit="$r/anchor-causal.jtPIT7/panels/fit.npy"; ids="$r/mistral-ffn-floor-v1/inputs.i64"
srcs=("$s" "$r/model-venv" "$r/lib" "$crc" "$pack/manifest.json")
out="$d/$phase";gib=4;children=()
case "$phase" in
kernel)
    mkdir "$d/native"
    docker run --rm --pull=never --network=none --entrypoint /bin/sh -v "$s:/src:ro" -v "$d/native:/build" \
      -v "$r/anchor-native.TVRyO7/compiler-debs:/debs:ro" -v "$r/anchor-allocate.LRK8uR/tools/cmake/data:/cmake:ro" \
      sha256:ee4aa7089fa71510297b404e13e026c7adfffea997be05a34accfd0cdad9fd9b -ec '
        dpkg -i /debs/*.deb
        /cmake/bin/cmake -S /src -B /build -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=OFF \
          -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 \
          -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
        /cmake/bin/cmake --build /build --target harpq_w4_fit -j2'
    sha256sum "$d/native/native/cuda/libharpq_w4_fit.so";exit;;
gram)
    srcs+=("$fit" "$model"/model-0000{1,2}-of-00002.safetensors)
    args=(scripts/collect_w4_activation.py "$fit" "$pack/manifest.json" "$model" "$out");;
fit)
    kernel="$d/native/native/cuda/libharpq_w4_fit.so"
    srcs+=("$kernel" "$d/gram" "$model"/model-0000{1,2}-of-00002.safetensors "$b/bank/manifest.json"
           "$b/bank"/*.{g0,t1} "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top)
    args=(scripts/fit_w4_activation.py "$b/bank" "$b/side" "$d/gram" "$model" "$crc" "$kernel" "$out"
          3edadf598542e059046be5c2dae52989308815d9fe1ce81f4e307da2263581cd);;
score|roles)
    srcs+=("$d/fit" "$ids" "$shared" "$b/bank/manifest.json" "$b/bank"/*.{g0,t1} "$b/side/manifest.json"
           "$b/side"/*.mlp.down_proj.top "$pack"/*.self_attn.*.{0,1,2,3})
    args=("$ids" "$pack" "$shared" "$crc" "$d/fit/manifest.json" "$out" "$b/bank" "$b/side")
    if [[ $phase == roles ]]; then srcs+=("$model"/model-0000{1,2}-of-00002.safetensors)
        args=(scripts/role_w4_activation.py "${args[@]}" "$model")
    else args=(scripts/score_w4_activation.py "${args[@]}" "$4"); fi;;
tiers)
    srcs+=("$d/fit/manifest.json" "$d/fit/diag"/*.mlp.{up,gate}_proj.t1 "$ids" "$shared" "$b/bank/manifest.json"
           "$b/bank"/*.g0 "$b/bank"/*.mlp.down_proj.{t1,t2,t3} "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top "$pack"/*.self_attn.*.{0,1,2,3})
    args=(scripts/score_w4_tiers.py "$ids" "$pack" "$shared" "$crc" "$d/fit/manifest.json" "$out" "$b/bank" "$b/side");;
storage-[abcd])
    case "$phase" in storage-a|storage-d) gib=4;; *) gib=2;; esac
    srcs+=("$d/fit/manifest.json" "$d/fit/diag"/*.mlp.{up,gate}_proj.t1 "$b/bank/manifest.json"
           "$b/bank"/*.g0 "$b/bank"/*.mlp.down_proj.{t1,t2,t3} "$pack"/*.self_attn.*.{0,1,2,3})
    args=(scripts/read_w4_tier_sweep.py "$pack/manifest.json" "$b/bank/manifest.json" "$d/fit/manifest.json" "$out/receipt.json" --gib "$gib");;
native)
    row=$4;gib=$5;[[ $row == 0 || $row == 32 ]] && [[ $gib == 2 || $gib == 4 ]] || exit 2
    out="$d/native-$row-$gib";basekernel="$r/qcompact.V3blrA/build/native/cuda/libharpq_anchor_fused.so"
    b1="$b/native/native/cuda/libharpq_w2_first.so";corr="$b/native/native/cuda/libharpq_w2_exception.so";index="$r/qlayer.cxf0UF/rows.sha"
    srcs+=("$d/fit/manifest.json" "$ids" "$shared" "$basekernel" "$b1" "$corr" "$index" "$b/bank/manifest.json"
           "$b/bank"/*.g0 "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top "$pack"/*.self_attn.*.{0,1,2,3})
    for f in "$d/fit/block"/*.t1; do children+=(--ro-bind "$f" "$b/bank/${f##*/}"); done
    args=(scripts/native_w2_first.py t4 "$row" "$gib" "$ids" "$pack" "$shared" "$index" "$crc" "$basekernel" "$b1"
          "$b/bank" "$out" --side "$b/side" --correction "$corr" --replacement "$d/fit/manifest.json");;
probe)
    gate="$r/anchor-causal.jtPIT7/panels/gate.npy"
    srcs+=("$d/fit" "$fit" "$gate" "$model"/model-0000{1,2}-of-00002.safetensors "$b/bank/manifest.json"
           "$b/bank"/*.{g0,t1} "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top)
    args=(scripts/probe_w4_activation.py "$fit" "$gate" "$pack/manifest.json" "$model" "$b/bank" "$b/side" "$d/fit" "$crc" "$out");;
*)
    exit 2;;
esac
mkdir -m700 "$out" "$out/tmp"
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out/tmp"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8 CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --unshare-net)
for p in "${srcs[@]}"; do fs+=(--ro-bind "$p" "$p"); done
fs+=("${children[@]}" --bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
systemd-run --user --quiet --scope -p MemoryMax="${gib}G" -p MemorySwapMax=0 -- \
  bwrap "${fs[@]}" --chdir "$s" -- "$py" -u "${args[@]}"
