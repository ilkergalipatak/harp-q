#!/usr/bin/env bash
# Frozen read-only service comparison. Fresh output only; no device files, writes or trim in replay.
set -euo pipefail
if (( $# != 1 )); then echo 'usage: extent_service.sh NEW_OUTPUT' >&2; exit 2; fi
out=$(realpath -m -- "$1")
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
trace=/home/ilkergalipatak/harpq-extents.OvDnT0/replay
weights=/home/ilkergalipatak/harpq-budget.Vff0L5/fixtures/full/weights
build=/home/ilkergalipatak/harpq-authclock.wDE0M9
lib="$build/helper/native/cuda/libharpq_torch_projection.so"
test "$(sha256sum "$lib" | cut -d' ' -f1)" = 472a8840360225dbacfe3879aba54f70c174a47db15ac210db06dff2c451582d
test "$(fio --version)" = fio-3.36
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
umask 077; mkdir -- "$out"
py=${PYTHON:-python3}
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
g++-12 -std=c++17 -O3 -Wall -Wextra -Werror -I"$build/study/native/include" scripts/replay_extent_service.cpp \
  "$lib" -lcudart -Wl,-rpath,"$(dirname "$lib")" -o "$out/replay"
"$py" scripts/extent_service.py prepare "$trace" "$weights" "$out"
uname -srv > "$out/kernel"
nvidia-smi --query-gpu=name,driver_version,pci.bus_id --format=csv > "$out/gpu"
findmnt -T "$weights" -o SOURCE,FSTYPE,OPTIONS > "$out/fs"
lsblk -d -o NAME,MODEL,SIZE > "$out/storage"
i=0
for lane in native fio fio native native fio fio native; do
  i=$((i+1))
  if [[ $lane == native ]]; then
    "$out/replay" "$weights" < "$out/plan" > "$out/$i-native.json"
  else
    fio --readonly --allow_file_create=0 --name=extent --ioengine=io_uring --direct=1 --iodepth=1 \
      --replay_no_stall=1 --read_iolog="$trace/warm-4.iolog" --output-format=json --output="$out/$i-fio.json"
  fi
done
"$py" scripts/extent_service.py audit "$trace" "$weights" "$out"
