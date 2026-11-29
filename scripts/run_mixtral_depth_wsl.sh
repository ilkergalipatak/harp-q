#!/usr/bin/env bash
# Offline only. Run from the tested source tree; FIRST and SECOND are BF16-only arguments.
set -euo pipefail
[[ $# == 3 || $# == 4 ]] || { echo 'usage: run_mixtral_depth_wsl.sh BASE DEPTH_DIR FULL_GPU_UUID [PRIOR_DEPTH_DIR]' >&2; exit 2; }
base=$1; depth=$2; gpu=$3
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="$gpu" LD_LIBRARY_PATH="$base/lib:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export TMPDIR="$base/scratch-ext4" HARPQ_DIRECT_IO_TEST_DIR="$base/scratch-ext4"
[[ $(findmnt -n -o FSTYPE -T "$depth") == ext4 ]] || { echo 'WSL ext4 storage required' >&2; exit 1; }
grep -qi microsoft /proc/sys/kernel/osrelease
py="$base/model-venv/bin/python"
lib="$base/build/native/cuda/libharpq_torch_projection.so"
[[ -s "$depth/packs/pins.json" ]]
out=$(mktemp -d "$depth/evidence.XXXXXX")
echo "$out"
pin=$(sha256sum "$depth/packs/pins.json" | cut -d' ' -f1)
panel="$base/assets/inputs"; second="$depth"; ext=(); third=()
if [[ $# == 4 ]]; then
  panel="$depth/new-ids.npy"; second=$4; ext=(--extended)
  third=(--third "$depth/model-00003-of-00019.safetensors")
fi
args=(--packs "$depth/packs" --pin-sha "$pin" --gpu "$gpu" --panel "$panel" --base-package "$base/assets/package" "${ext[@]}")
worker=(--meta "$base/first-shard-rebuild.KTswJZ/meta" --inputs "$out/inputs" --lib "$lib")
sha256sum scripts/{prepare_mixtral_depth,mixtral_depth_worker,audit_mixtral_depth,run_mixtral_block,mixtral_vo_worker}.py \
  src/harpq/mixtral_depth.py "${BASH_SOURCE[0]}" > "$out/source.sha256"
if [[ $# == 4 ]]; then
  sha256sum src/harpq/lazy_experts.py scripts/freeze_mixtral_depth5.py >> "$out/source.sha256"
fi
"$py" -m unittest discover -s tests >"$out/cpu.log" 2>&1
for name in bf16 dense33 trace33 dense32 trace32; do
  extra=()
  if [[ $name == bf16 ]]; then
    mode=bf16; arm=0
    extra=(--first "$base/assets/model-00001-of-00019.safetensors" --second "$second/model-00002-of-00019.safetensors" "${third[@]}")
  else
    mode=${name%??}; arm=${name: -2}
  fi
  echo "starting $name"
  "$py" scripts/mixtral_depth_worker.py "$mode" "$arm" "${args[@]}" "${worker[@]}" "${extra[@]}" \
    --out "$out/$name" >"$out/$name.log" 2>"$out/$name.stderr"
  echo "completed $name"
done
for name in audit replay; do
  "$py" scripts/audit_mixtral_depth.py "${args[@]}" --root "$out" \
    --anchor "$base/harpq-wsl-horizon.bLmkkY/audit.json" --out "$out/$name.json"
done
cmp "$out/audit.json" "$out/replay.json"
sha256sum "$out/audit.json"
