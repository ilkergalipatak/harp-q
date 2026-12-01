#!/usr/bin/env bash
# Independent WSL GPU-0 replication; OUT must not exist. No downloads.
set -euo pipefail
[[ $# == 5 ]] || { echo 'ROOT SRC MARIAN FRESH_OUT CRC_LIB' >&2; exit 2; }
r=$(realpath -e "$1"); src=$(realpath -e "$2"); mar=$(realpath -e "$3"); v=$(realpath -m "$4"); crc=$(realpath -e "$5")
[[ "$src" == "$r/"* && "$mar" == "$r/"* && "$v" == "$r/"* && "$crc" == "$r/"* ]]
mkdir -m700 "$v"; core="$mar/six-fc2/core"; fix="$v/fixture"; py="$r/model-venv/bin/python"
gpu=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export CUDA_VISIBLE_DEVICES="$gpu" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$src/src:$src/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib"
scope=(systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 --)
locks="$(getent passwd "$(id -u)" | cut -d: -f6)/.cache/harpq-gpu-locks"
[[ -d "$locks" ]]
"${scope[@]}" "$py" "$src/scripts/marian_encoder_stage.py" prepare "$core" "$fix" "$crc" >"$v/manifest.json"
cp "$v/manifest.json" "$fix/manifest.json"; read -r pin _ < <(sha256sum "$v/manifest.json")
for mode in resident stream; do
  paths=("$src/src" "$src/scripts" "$r/model-venv" "$r/lib" "$crc" "$fix/config.json" "$fix/manifest.json")
  if [[ $mode == resident ]]; then paths+=("$core/shared.pt" "$core/seal.json")
  else paths+=("$fix/common.pt"); for i in {0..5}; do paths+=("$fix/layer-$i.me1"); done; fi
  mounts=(); for p in "${paths[@]}"; do mounts+=(--ro-bind "$p" "$p"); done
  "${scope[@]}" bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" \
    "${mounts[@]}" --bind "$locks" "$locks" --tmpfs /tmp --setenv TMPDIR /tmp --chdir "$src" -- \
    "$py" scripts/marian_encoder_stage.py "$mode" "$core" "$fix" "$crc" --pin "$pin" \
    --original "$mar/assets/pytorch_model.bin" >"$v/$mode.json"
done
read -r resident _ < <(sha256sum "$v/resident.json"); read -r stream _ < <(sha256sum "$v/stream.json")
"$py" "$src/scripts/audit_marian_encoder_stage.py" "$core" "$v" "$pin" "$resident" "$stream" >"$v/verified.json"
cd "$v"; sha256sum manifest.json resident.json stream.json verified.json >archive-files.sha256
tar czf replay.tgz archive-files.sha256 manifest.json resident.json stream.json verified.json
