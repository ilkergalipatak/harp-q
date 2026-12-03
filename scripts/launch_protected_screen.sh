#!/usr/bin/env bash
# Start from the archived physical Mistral bank, with its pinned Python/pack paths.
set -eCuo pipefail
here=$(dirname "$(realpath "$0")")
archive=$(realpath ..)
export PYTHONPATH="$here:$archive:$archive/..:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
out=$(realpath "$1")
fit=$(realpath "$2")
case "$3" in
  rehearsal) capture="$A"; pin=f235e3419fcbac1da8f0a4113c232875a8ab4ca9a9d5f5e304c5e7c1e3fa7ca5; seal=();;
  fresh) capture=$(realpath "$4"); pin="$5"; seal=(--seal "$6");;
  *) exit 2;;
esac
cd "$out"
sha256sum "$here/run_protected_screen.py" "$here/protected_rate.py" "$here/launch_protected_screen.sh" > worker.sha256
common=(--out "$out" --archive "$archive" --fit "$fit" --capture "$capture" --capture-pin "$pin" "${seal[@]}")
phase() {
  sha256sum -c --quiet worker.sha256
  systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" -u "$here/run_protected_screen.py" "$@" "${common[@]}"
}
phase policy > policy.log 2>&1
policy=$(sha256sum policy.json | cut -d' ' -f1)
phase error --policy-pin "$policy" > error.log 2>&1
error=$(sha256sum error.json | cut -d' ' -f1)
phase audit --policy-pin "$policy" --error-pin "$error" > audit.log 2>&1
sha256sum policy.json error.json audit.json
