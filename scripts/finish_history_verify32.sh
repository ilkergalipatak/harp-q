#!/usr/bin/env bash
# Only run after all eight private MPS runs ended. No concurrency, retries or overwrite.
set -eu -o pipefail
if [[ $# != 5 ]]; then echo 'usage: PYTHON=... bash finish_history_verify32.sh FIXTURE IDS HELPER PRIOR_PROOF NEW_OUTPUT' >&2; exit 2; fi
B=$1; ids=$2; lib=$3; prior=$4; out=$5
mkdir -m 700 "$out"
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=${PYTHON:-python3}
test -f "$B/verify32-r31-serial-B/scope.json"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
"$py" scripts/audit_history_verify32.py --root "$B" --ids "$ids" --proof "$prior" --out "$out/pairs.json"
"$py" scripts/check_history_rollback.py > "$out/kv.json"
args=(--model mistral-repaired --assets "$B/fixtures" --library "$lib" --prefix 2 --cache-mib 256 256
      --compact-ram --extent-reads --trusted-demand-sha256 5c63d1b7c1c1dbee3e688554f335c5078934fa6dc32b03f53fe4a9f256866430
      --max-new-tokens 8 --prompt "Türkiye'nin başkenti" --prompt "one two three, one two three, one two" --stream)
"$py" scripts/generate_packed.py "${args[@]}" > "$out/cli-serial.jsonl"
"$py" scripts/generate_packed.py "${args[@]}" --history-verify > "$out/cli-verify.jsonl"
"$py" scripts/check_history_cli.py "$out/cli-serial.jsonl" "$out/cli-verify.jsonl" > "$out/cli.json"
"$py" scripts/history_panel.py --package "$B/fixtures/full" --library "$lib" --ids "$ids" --out "$out/panel.json"
sha256sum "$out/"*.json
