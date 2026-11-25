#!/usr/bin/env bash
# Opt-in functionality on the target GPU; this harness does not impose a process memory cap.
set -euo pipefail
if (( $# != 3 )); then echo 'usage: budget_history_cli.sh ASSETS NATIVE_LIBRARY NEW_ABSOLUTE_OUTPUT' >&2; exit 2; fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
out=$3;py=${PYTHON:-python3}
[[ $out == /* && ! -e $out ]]
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)
[[ $gpu == 'NVIDIA GeForce RTX 4090' ]]
lib=$(sha256sum -- "$2");[[ ${lib%% *} == 472a8840360225dbacfe3879aba54f70c174a47db15ac210db06dff2c451582d ]]
umask 077
mkdir -- "$out"
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
pin=5c63d1b7c1c1dbee3e688554f335c5078934fa6dc32b03f53fe4a9f256866430
for ram in 256 1280; do
    for lane in serial verify; do
        clients=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
        [[ -z $clients ]] || { echo 'GPU has another compute client'; exit 1; }
        opts=()
        if [[ $lane == verify ]]; then opts+=(--history-verify); fi
        "$py" scripts/generate_packed.py --model mistral-repaired --assets "$1" --library "$2" \
            --prompt 'one two three, one two three, one two' --max-new-tokens 8 --stream \
            --aligned-read-budget-bytes 4294967296 --eligible-prefixes 2 3 --cache-mib 256 "$ram" \
            --compact-ram --extent-reads --trusted-demand-sha256 "$pin" "${opts[@]}" \
            > "$out/$ram-$lane.jsonl" 2> "$out/$ram-$lane.stderr"
    done
done
"$py" scripts/check_budget_history_cli.py "$out"
sha256sum "$out/audit.json"
