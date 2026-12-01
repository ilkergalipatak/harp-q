#!/usr/bin/env bash
# Only two prompts cross the isolation boundary. No oracle, models, or future IDs.
set -euo pipefail
[[ $# == 5 ]] || exit 2
r=$1; ctx=$2; d=$3; arm=$4; pin=$5; gn=$(dirname "$ctx")
src="$d/src"; out="$d/$arm/pilot"; exe="$d/$arm/build/native/cuda/harpq_granite_full"
case "$arm" in
  tight) mib=224; slots="$gn/tight16-v1/maps/frequency1.slots";;
  wide) mib=384; slots="$gn/small-cache-v1/maps/frequency2.slots";;
  *) exit 2;;
esac
[[ $(sha256sum "$exe" | cut -c1-64) == "$pin" ]]
ids="$d/input/prompts.txt"; idpin=$(sha256sum "$ids" | cut -c1-64)
cert="$ctx/frame-cert-v1/frames.hqgf1"; pack="$ctx/paired-native-v1/bundle"
script="$src/scripts/granite_native_period.py"; mkdir "$out"
systemd-run --user --quiet --scope -p MemoryMax="${mib}M" -p MemorySwapMax=0 -- \
  bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" \
    --ro-bind "$r/lib" "$r/lib" --ro-bind "$exe" "$exe" --ro-bind "$script" "$script" \
    --ro-bind "$gn/capture/inventory.txt" "$gn/capture/inventory.txt" \
    --ro-bind "$gn/full-v1/shared" "$gn/full-v1/shared" --ro-bind "$pack" "$pack" \
    --ro-bind "$cert" "$cert" --ro-bind "$slots" "$slots" --ro-bind "$ids" "$ids" \
    --bind "$out" "$out" --chdir "$out" --tmpfs /tmp --setenv TMPDIR /tmp --setenv PYTHONPATH "" \
    /usr/bin/python3 "$script" "$exe" "$gn/capture" "$pack" "$out" "$pin" \
      --shared "$gn/full-v1/shared" --slots "$slots" --pairs 1 --histories "$ids" --history-sha "$idpin" \
      --layout paired --prompt-only --frame-cert "$cert" --positions 64 --host "$mib"
