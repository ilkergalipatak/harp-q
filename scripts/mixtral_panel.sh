#!/usr/bin/env bash
# All inputs are local. Fresh output directories; no downloader or package mutation.
set -euo pipefail
if [[ $# != 6 ]]; then
  echo 'usage: mixtral_panel.sh NEW_RUN PACKAGE LIBRARY METADATA EXISTING_SHARD SOURCE_IDS' >&2; exit 2
fi
root=$1; package=$2; lib=$3; meta=$4; shard=$5; ids=$6
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
py=${PYTHON:-python3}
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
umask 077
receipt=d5bb96f3f35d6da017624bf094fceccfd4899b536f9660117cf2d0e56982dd1b
table=015a29db4224bfff54d266e8405346d1dac76545132bd537e2303e31d99d5882
pin=75b836b82c1f6554ac40e570c8a03022909a9f926ee5c18ab56349be12ef3170
mkdir -- "$root/results"
args=(--kind pretrained --library "$lib" --package "$package" --receipt-sha "$receipt"
      --panel "$root/inputs" --panel-ids "$ids" --panel-sha "$pin")
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)
jobs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ $gpu == 'NVIDIA GeForce RTX 4090' && -z $jobs ]]
"$py" scripts/run_mixtral_block.py original "${args[@]}" --panel-prefix 0 --shard "$shard" \
  --metadata "$meta" --out "$root/results/original"
for p in 1 2 3 4; do
  "$py" scripts/run_mixtral_block.py oracle "${args[@]}" --panel-prefix "$p" --out "$root/results/q$p"
  strace -f -qq -yy -s 0 --status=successful -e trace=pread64,read,readv,preadv,preadv2,mmap \
    -o "$root/results/s$p.sync" "$py" scripts/run_mixtral_block.py stream "${args[@]}" \
    --panel-prefix "$p" --opening demand-stage --demand-set-sha256 "$table" --protect-current \
    --io-witness --out "$root/results/s$p" 2>"$root/results/s$p.direct"
done
