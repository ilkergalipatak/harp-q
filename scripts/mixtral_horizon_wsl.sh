#!/usr/bin/env bash
# Quality replication only. Use WSL ext4; never use the other GPUs or download data.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ $# == 2 ]] || { echo 'usage: bash scripts/mixtral_horizon_wsl.sh --plan|--probe|--check|--run GPU-<full-uuid>' >&2; exit 2; }
mode=$1; gpu=$2
base=${HARPQ_WSL_BASE:-"$HOME/harpq-wsl-preflight.LPsJWC"}
assets=${HARPQ_WSL_ASSETS:-"$base/assets"}
lib="$base/build/native/cuda/libharpq_torch_projection.so"
shard="$assets/model-00001-of-00019.safetensors"
common=(--long-decode --wsl-gpu "$gpu" --panel "$assets/inputs" --package "$assets/package")
args=("${common[@]}" --shard "$shard" --trace "$lib")
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="$gpu"
case "$mode" in
  --plan)
    plan_py=python3
    if [[ -x $base/venv/bin/python ]]; then plan_py=$base/venv/bin/python; fi
    exec "${PYTHON:-$plan_py}" scripts/run_mixtral_phase.py --plan --root PLANNED_FRESH_RUN "${args[@]}" ;;
  --probe|--check|--run) ;;
  *) echo "unknown mode: $mode" >&2; exit 2 ;;
esac
grep -qi microsoft /proc/sys/kernel/osrelease || { echo 'WSL2 required' >&2; exit 1; }
py=${PYTHON:-"$base/model-venv/bin/python"}
export LD_LIBRARY_PATH="$base/lib:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="$base/scratch-ext4" HARPQ_DIRECT_IO_TEST_DIR="$base/scratch-ext4"
ext4() {
  [[ -d $1 && $(findmnt -n -o FSTYPE -T "$1") == ext4 ]] || { echo "WSL ext4 directory required: $1" >&2; exit 1; }
}
ext4 "$base"; ext4 "$TMPDIR"
if [[ $mode != --probe ]]; then
  for file in "$shard" "$assets/inputs/protocol.json" "$assets/inputs/ids.npy" \
      "$assets/package/receipt.json" "$assets/package/demand-set.json"; do
    [[ -f $file && -r $file ]] || { echo "missing experiment input: $file" >&2; exit 1; }
  done
  ext4 "$assets/package"; ext4 "$assets/inputs"
fi
probe=("$py" scripts/mixtral_wsl_probe.py --gpu "$gpu" --library "$lib")
if [[ $mode != --probe ]]; then probe+=(--assets "$assets"); fi
if [[ $mode != --run ]]; then exec "${probe[@]}"; fi
umask 077
run=$(mktemp -d "$base/harpq-wsl-horizon.XXXXXX")
echo "Evidence directory: $run"
"${probe[@]}" | tee "$run/preflight.json"
git rev-parse HEAD > "$run/source.rev"
export PATH="$(dirname -- "$py"):$PATH"
make test PYTHON="$py" > "$run/portable.log" 2>&1 || { tail -30 "$run/portable.log" >&2; exit 1; }
"$py" scripts/run_mixtral_phase.py --root "$run" "${args[@]}"
for name in audit replay; do
  "$py" scripts/audit_mixtral_phase.py --root "$run" "${common[@]}" --out "$run/$name.json"
done
cmp "$run/audit.json" "$run/replay.json"
sha256sum "$run/audit.json"
