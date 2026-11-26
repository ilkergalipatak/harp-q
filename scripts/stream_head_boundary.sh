#!/usr/bin/env bash
# Functional evidence (untimed). Trace only the two embedding/head sources and the forbidden dense head.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ $# != 6 ]]; then echo 'usage: PYTHON FULL_PACKAGE NATIVE_LIB ROW_INDEX SEALED_DIR NEW_OUTPUT' >&2; exit 2; fi
py=$1; full=$(realpath -e -- "$2"); lib=$(realpath -e -- "$3"); index=$(realpath -e -- "$4")
seal=$(realpath -e -- "$5"); out=$(realpath -m -- "$6")
umask 077; mkdir -- "$out"
export HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
trace=(strace -f -qq -yy -s 12 -e trace=openat,read,mmap,pread64,preadv,preadv2 -P "$seal/head.safetensors"
       -P "$full/shared/model.embed_tokens.weight.safetensors" -P "$full/shared/lm_head.weight.safetensors")
gen=("$py" scripts/generate_packed.py --model mistral-repaired --assets "$(dirname -- "$full")" --library "$lib"
     --prompt 'The sky is' --stream --eligible-prefixes 2 --cache-mib 704 256 --compact-ram --extent-reads
     --trusted-demand-sha256 5c63d1b7c1c1dbee3e688554f335c5078934fa6dc32b03f53fe4a9f256866430
     --embedding-row-index "$index" --stream-output-head "$seal" --max-new-tokens 1)
if "${trace[@]}" -o "$out/reject.trace" "${gen[@]}" --aligned-read-budget-bytes 4058071039 >"$out/reject.out" 2>"$out/reject.err"; then
  echo 'insufficient budget unexpectedly succeeded' >&2; exit 1
fi
"${trace[@]}" -o "$out/exact.trace" "${gen[@]}" --aligned-read-budget-bytes 4058071040 >"$out/exact.out" 2>"$out/exact.err"
"$py" scripts/audit_output_trace.py "$out"
