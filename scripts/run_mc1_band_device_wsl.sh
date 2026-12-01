#!/usr/bin/env bash
# Offline two-matrix qualification. Empty project mount before adding any runtime inputs.
set -euo pipefail
set -C
if (( $#!=6 )); then echo 'usage: prepare|cpu|gpu SCREEN_ROOT WSL_ROOT MC1_PACK CRC PYTHON' >&2; exit 2; fi
mode=$1; base=$2; root=$3; pack=$4; crc=$5; py=$6
z="$base/compact-device-v1"; src="$z/src"; fx="$z/fixture"
files="$base/files-v1"; raw="$base/raw.json"; io="$files/raw.json"
cd "$src"; export PYTHONPATH="$src/src:$src/scripts" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
h(){ sha256sum "$1" | cut -c1-64; }
test "$(h "$z/qualification.tgz")" = "${HARPQ_MBL1_QUAL_SHA:?}"
case "$mode" in
prepare)
  mkdir -m700 "$fx"
  export CUDA_VISIBLE_DEVICES=""
  systemd-run --user --quiet --scope -p MemoryMax=1G -p MemorySwapMax=0 -- ionice -c3 nice -n 19 \
    "$py" scripts/qualify_mc1_band_device.py prepare "$pack" "$root/qhost.TyC18z/capture" "$raw" "$io" "$crc" "$fx" > "$fx/fixture.json"
  (cd "$fx"; sha256sum fixture.json inputs.npy reference.npy > prepared.sha256)
  cat "$fx/prepared.sha256"; exit 0;;
cpu) lib="$z/band-host.so"; export CUDA_VISIBLE_DEVICES="";;
gpu)
  test "${CUDA_VISIBLE_DEVICES:?}" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
  prior="$base/dev-after-history-v1"
  test -s "$z/cpu/verified.json"
  "$py" -c 'import json,sys; v=json.load(open(sys.argv[1])); assert v["mode"]=="cpu" and v["passed"] and v["cases"]==100 and v["checked_values"]==400' "$z/cpu/verified.json"
  echo "$$" > "$z/gpu-supervisor.pid"
  if [[ ! -s "$prior/receipts.sha256" ]]; then
    pid=$(<"$prior/supervisor.pid"); [[ "$pid" =~ ^[0-9]+$ ]]
    grep -Fq run_mc1_down_band_dev_wsl.sh "/proc/$pid/cmdline"
    echo "waiting for live development supervisor $pid"
    tail --pid="$pid" -s 10 -f /dev/null
  fi
  test -s "$prior/receipts.sha256" || { echo 'development job did not seal; no GPU run' >&2; exit 1; }
  (cd "$prior"; sha256sum -c receipts.sha256)
  admit=$("$py" -c 'import json,sys; from pathlib import Path; from hashlib import sha256; p=Path(sys.argv[1]); h=lambda q:sha256(q.read_bytes()).hexdigest(); a=json.loads((p/"half/verified.json").read_bytes()); c=json.loads((p/"control/verified.json").read_bytes()); assert c["reproduced"] is True and a["targets"]==4096 and a["storage"]==sys.argv[2] and a["candidate"]==h(p/"half/result.json") and a["control"]==c["control"]==h(p/"control/result.json") and h(p/"worker.tgz")=="917f86ad0b9a77dce6b3071a6286d4fb479a6980735c12dc2024f351fbe31bf9"; print("yes" if a["advance"] is True else "no")' "$prior" "$(h "$io")")
  if [[ "$admit" == no ]]; then echo 'Development quality gate failed. GPU not admitted.' | tee "$z/gpu-not-admitted.txt"; exit 0; fi
  lib="$z/build/native/cuda/libharpq_mc1_band_gemv.so"
  test "$(h "$lib")" = da5bba3bb252f042a06c27b23fdb2303fac3a9a37118b5cd383a3a9aa0512902
  "$py" -c 'from harpq.mixtral_wsl import check_idle; import os; check_idle(os.environ["CUDA_VISIBLE_DEVICES"])'
  HARPQ_MBL1_LIB="$lib" "$py" -m unittest discover -s tests -p test_mc1_band_cuda.py;;
*) exit 2;;
esac
out="$z/$mode"; mkdir -m700 "$out" "$out/tmp"; export TMPDIR="$out/tmp"
test "$(h "$fx/fixture.json")" = "${HARPQ_MBL1_FIXTURE_SHA:?}"
args=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$root" --unshare-net)
paths=("$src" "$("$py" -c 'import sys;print(sys.prefix)')" "$root/lib" "$lib" "$crc" "$fx/inputs.npy" "$fx/fixture.json" "$pack/manifest.json")
for i in 0 1; do
  name="model.layers.$i.mlp.down_proj"; paths+=("$files/$name.mbl1")
  for ((j=0;j<i+2;j++)); do paths+=("$pack/MC1-$name.$j"); done
done
for path in "${paths[@]}"; do args+=(--ro-bind "$path" "$path"); done
args+=(--bind "$out" "$out")
if [[ "$mode" == gpu ]]; then args+=(--bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks"); fi
systemd-run --user --quiet --scope -p MemoryMax=2G -p MemorySwapMax=0 -- ionice -c3 nice -n 10 \
  bwrap "${args[@]}" --chdir "$src" -- "$py" scripts/qualify_mc1_band_device.py execute \
  "$fx" "$pack" "$files" "$crc" "$lib" "$out" "$HARPQ_MBL1_FIXTURE_SHA" "$mode" > "$out/raw.json"
"$py" scripts/qualify_mc1_band_device.py audit "$fx" "$pack" "$raw" "$io" "$out" "$HARPQ_MBL1_FIXTURE_SHA" "$(h "$out/raw.json")" > "$out/report.pending.json"
ln "$out/report.pending.json" "$out/verified.json"
(cd "$out"; sha256sum raw.json output.npy verified.json > receipts.sha256; cat receipts.sha256 verified.json)
