#!/usr/bin/env bash
# This experiment is offline; --plan neither contacts a host nor opens model files.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
base=/home/ilkergalipatak
old=$base/harpq-mixtral-first.aV9Pq2
panel=$base/harpq-mlp-confirm.X9PiWh/inputs
build=$base/harpq-expert-packet-auth.a5Vzzl/bridge/build/trace
lib=$build/native/cuda/libharpq_torch_projection.so
shard=$old/model-00001-of-00019.safetensors
package=$old/demand-check/package
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
common=(--long-decode --panel "$panel" --package "$package")
case "${1:-}" in
  --plan)
    [[ $# == 1 ]]
    exec "${PYTHON:-python3}" scripts/run_mixtral_phase.py --plan --root PLANNED_FRESH_RUN \
      "${common[@]}" --shard "$shard" --trace "$lib" ;;
  --run) [[ $# == 1 ]] ;;
  *) echo 'usage: bash scripts/mixtral_horizon_linux.sh --plan | --run' >&2; exit 2 ;;
esac
[[ $(uname -s) == Linux ]] || { echo 'RTX/Linux required for --run' >&2; exit 1; }
py=${PYTHON:-$base/harpq-model-pilot.XXprIs/venv/bin/python}
[[ -r $shard && -r $lib && -r $panel/ids.npy && -r $package/receipt.json ]]
grep -Eq '^HARPQ_ENABLE_CUDA:[^=]+=ON$' "$build/CMakeCache.txt"
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == 'NVIDIA GeForce RTX 4090' ]]
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
umask 077
run=$(mktemp -d "$base/harpq-horizon.XXXXXX")
echo "Evidence directory: $run"
git rev-parse HEAD > "$run/source.rev"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv > "$run/gpu.csv"
make test PYTHON="$py" > "$run/portable.log" 2>&1 || { tail -30 "$run/portable.log" >&2; exit 1; }
"$py" scripts/run_mixtral_phase.py --root "$run" "${common[@]}" --shard "$shard" --trace "$lib"
for name in audit replay; do
  "$py" scripts/audit_mixtral_phase.py --root "$run" "${common[@]}" --out "$run/$name.json"
done
cmp "$run/audit.json" "$run/replay.json"
sha256sum "$run/audit.json"
