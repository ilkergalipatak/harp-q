#!/usr/bin/env bash
# Inspect the pre-existing witness pack only; mask the entire research root
# before binding the explicitly allowed files back into the worker.
set -euo pipefail
if (( $# != 7 )); then
  echo 'usage: ROOT STUDY PYTHON PACK CRC DEBS CMAKE_DIR' >&2; exit 2
fi
r=$1; job=$2; py=$3; pack=$4; crc=$5; debs=$6; cm=$7
src="$job/src"; out="$job/out"; holes="$job/holes"
test -d "$src" && test ! -e "$out" && test ! -e "$job/build"
mkdir -m700 "$out"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$src/src:$src/scripts"
cd "$src"
make test PYTHON="$py" > "$out/cpu.log" 2>&1
tail -4 "$out/cpu.log"
bash scripts/build_qcompact_wsl.sh "$job" "$debs" "$cm" harpq_gate_table > "$out/build.log" 2>&1
lib="$job/build/native/cuda/libharpq_gate_table.so"
test -s "$lib"
args=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --unshare-net)
for v in "$src" "$("$py" -c 'import sys;print(sys.prefix)')" "$r/lib" "$pack" "$crc" "$lib"; do
  args+=(--ro-bind "$v" "$v")
done
args+=(--dir "$holes")
for mode in no-table no-w4 no-w6 no-w8; do
  dest="$holes/$mode"; args+=(--dir "$dest")
  if [[ "$mode" != no-table ]]; then args+=(--ro-bind "$pack/table.page" "$dest/table.page"); fi
  for i in 1 31; do
    for s in 0 1 2 3; do
      case "$mode:$s" in no-w4:1|no-w6:2|no-w8:3) continue;; esac
      f="model.layers.$i.mlp.gate_proj.$s"; args+=(--ro-bind "$pack/$f" "$dest/$f")
    done
  done
done
args+=(--bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- \
  bwrap "${args[@]}" --chdir "$src" -- "$py" -u scripts/qualify_gate_table_device.py \
    "$pack" "$holes" "$lib" "$crc" "$out/verified.json"
cd "$job"
sha256sum build/native/cuda/libharpq_gate_table.so out/verified.json
