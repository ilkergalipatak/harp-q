#!/usr/bin/env bash
# Isolated physical GPU 0; reuse only the existing verified GGUF and shared libraries.
set -euo pipefail
umask 077
r=$1;d=$2;ext=$3;s="$d/src";a="$r/anchor-allocate.LRK8uR";ex="$a/llama-build/bin"
exe="$d/reuse-control22";gg="$ext/private/q4.gguf"
phase=${4:-primary};cells=(a-2 a-4 b-4 b-2);flags=();prefix=reuse-q4;ids="$d/reuse-ids.i64";row=0
case "$phase" in
  primary) ;;
  prepare-history|history)
    exe="$d/history-control10";flags=(-DHARPQ_HISTORY64 -DHARPQ_SMALLER_BOARD)
    if [[ $phase == history ]];then
      row=${6:-};[[ $row == 16 || $row == 48 ]] && [[ ${5:-} =~ ^[ab]-4$ ]] || exit 2
      ids="$d/reuse-row$row.i64";prefix="history-r$row-q10";cells=("$5")
    fi;;
  prepare-small|small)
    exe="$d/hot-control10";flags=(-DHARPQ_SMALLER_BOARD);prefix=hot-q10
    if [[ $phase == small ]];then [[ ${5:-} =~ ^[ab]-[24]$ ]] || exit 2;cells=("$5");fi;;
  *) exit 2;;
esac
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export LD_LIBRARY_PATH="$ex:$r/lib:/usr/lib/wsl/lib" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8
if [[ $phase != small && $phase != history ]];then
test ! -e "$exe"
echo "08d383e8edaf62ea6bdf18788f53301120a23b435e87443b74f632991df73fc3  $ext/toolchain.sha256" | sha256sum -c -
sha256sum -c "$ext/toolchain.sha256"
echo "5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32  $gg" | sha256sum -c -
g++ -O2 -std=c++17 "${flags[@]}" -I"$a/llama/include" -I"$a/llama/ggml/include" "$s/scripts/llama_reuse22.cpp" \
  -L"$ex" -Wl,-rpath-link,"$ex" -lllama -lggml -lggml-base -o "$exe"
sha256sum "$exe"
if [[ $phase == prepare-* ]];then exit 0;fi
fi
for cell in "${cells[@]}";do
  g=${cell#*-};out="$d/$prefix-$cell";mkdir -m700 "$out"
  fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --tmpfs /mnt/c --unshare-net)
  for f in "$s" "$r/model-venv" "$r/lib" "$exe" "$ex" "$gg" "$ids" /mnt/c/Windows/System32/nvidia-smi.exe;do fs+=(--ro-bind "$f" "$f");done
  fs+=(--bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
  systemd-run --user --quiet --scope -p MemoryMax="${g}G" -p MemorySwapMax=0 -- bwrap "${fs[@]}" --chdir "$s" -- \
    "$r/model-venv/bin/python" scripts/measure_reuse_q4.py "$exe" "$gg" "$ids" "$out" "$g" --history-row "$row"
done
