#!/usr/bin/env bash
# One fresh model-free worker scope; run twice per mode for the free-memory screen.
set -euo pipefail
[[ $# == 6 || $# == 7 ]] || { echo 'ROOT WITNESS_DIR BUDGET MODE REPEAT EXE_SHA [LATE64_OPERANDS_SHA]' >&2; exit 2; }
r=$1; d=$2; budget=$3; mode=$4; rep=$5; pin=$6
build=$budget
case $budget in tight) host=224;; wide) host=384;; diagnostic) host=1536; build=tight;; *) exit 2;; esac
if [[ $mode == compact-late64 ]]; then
  [[ $# == 7 && $7 =~ ^[a-f0-9]{64}$ && $budget != diagnostic && $rep == 1 ]] || exit 2
else
  [[ $# == 6 && ($mode == control || $mode == vendor || $mode == compact) && ($rep == 1 || $rep == 2) ]] || exit 2
fi
exe="$d/$build/build/native/cuda/harpq_granite_vendor_witness"
if [[ $mode == compact* ]]; then exe="$d/$build/build/native/cuda/harpq_granite_compact_witness"; fi
lib="$r/model-venv/lib/python3.12/site-packages/nvidia/cublas/lib"
check() { [[ $(sha256sum "$1" | cut -c1-64) == "$2" ]]; }
check "$exe" "$pin"
bind=()
if [[ $mode != compact* ]]; then
  check "$lib/libcublas.so.12" d9343511e1d2ed51e4d65fa94a25cb8f73b0ebc5ae5487da794e18e6950c98dc
  check "$lib/libcublasLt.so.12" a4ddaed1410acc604815f0e84cdd6c4a70c61cfd2b95dc96360f0799169f0374
  for so in libcublas.so.12 libcublasLt.so.12; do bind+=(--ro-bind "$lib/$so" "$lib/$so"); done
fi
check "$d/golden/operands" "${7:-db1576d9b4689ccc96cdbecbab76afce8cfe5d97f4780da39bde9d6c27779bbd}"
out="$d/$budget/$mode-$rep"; mkdir -p "$d/$budget"; mkdir "$out"
unit="harpq-bmm-$budget-$mode-$rep-$$.scope"; echo "$unit" >"$out/unit"
rc=0
systemd-run --user --unit="$unit" --quiet --scope -p MemoryMax="${host}M" -p MemorySwapMax=0 -- \
  bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" \
  --ro-bind "$r/lib/libcudart.so.12" "$r/lib/libcudart.so.12" \
  "${bind[@]}" \
  --ro-bind "$exe" "$exe" --ro-bind "$d/golden/operands" "$d/golden/operands" \
  --bind "$out" "$out" --chdir "$out" --tmpfs /tmp \
  --setenv CUDA_VISIBLE_DEVICES GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8 \
  --setenv CUBLAS_WORKSPACE_CONFIG :16:8 --setenv LD_LIBRARY_PATH "$lib:$r/lib:/usr/lib/wsl/lib" \
  /bin/bash -ec '
    cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
    test "$(cat "$cg/memory.max")" = "$5" && test "$(cat "$cg/memory.swap.max")" = 0
    test ! -e "$4/reference"
    rc=0; "$1" "$2" <"$3" >output 2>native.log || rc=$?
    { echo "rc $rc"; cat "$cg/memory.max" "$cg/memory.swap.max" "$cg/memory.peak" "$cg/memory.events"; } >scope
    exit "$rc"' _ "$exe" "$mode" "$d/golden/operands" "$d/golden" "$((host<<20))" || rc=$?
if ((rc)); then
  journalctl --user -u "$unit" --no-pager >"$out/unit.log"
  grep -E 'OOM killer|oom-kill' "$out/unit.log" >"$out/oom.txt" || :
fi
exit "$rc"
