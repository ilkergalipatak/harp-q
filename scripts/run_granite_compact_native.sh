#!/usr/bin/env bash
# Isolated prompt-only worker; reference/publisher/old pack and alternate expert banks not visible.
set -euo pipefail
[[ $# == 6 || $# == 7 ]] || exit 2
r=$(realpath -e "$1"); ctx=$(realpath -e "$2"); d=$(realpath -e "$3"); panel=$4; b=$5; pin=$6
[[ "$d" == "$r/"* && "$ctx" == "$r/"* && "$panel" =~ ^(regression|confirmation)$ ]] || exit 2
gn=$(dirname "$ctx"); q=$(dirname "$d"); exe="$d/$b/build/native/cuda/harpq_granite_full"
tag=${7:-q-serial}; flags=(); layout=compact; capture=$d; pack="$q/pack"; metadata=("$d/compact.idx")
case "$tag" in
  q-serial) ;;
  q-ahead|p[0-3]-compact) flags=(--read-ahead);;
  p[0-3]-framed)
    flags=(--read-ahead --frame-cert "$ctx/frame-cert-v1/frames.hqgf1"); layout=paired
    capture="$gn/capture"; pack="$ctx/paired-native-v1/bundle"
    metadata=("$capture/inventory.txt" "${flags[2]}")
    exe="$ctx/full64-gate8-repair-v1/$b/build/native/cuda/harpq_granite_full";;
  *) exit 2;;
esac
case "$b" in tight) mib=224; slots="$gn/tight16-v1/maps/frequency1.slots";;
  wide) mib=384; slots="$gn/small-cache-v1/maps/frequency2.slots";; *) exit 2;; esac
read -r actual _ < <(sha256sum "$exe"); [[ "$actual" == "$pin" ]]
out="$d/$panel/$b/$tag"; mkdir -m700 "$out"
ids="$d/$panel/input/prompts.txt"; read -r idpin _ < <(sha256sum "$ids")
script="$d/src/scripts/granite_native_period.py"
paths=("$r/lib" "$exe" "$script" "${metadata[@]}" "$gn/full-v1/shared" "$pack" "$slots" "$ids")
mounts=(); for x in "${paths[@]}"; do mounts+=(--ro-bind "$x" "$x"); done
systemd-run --user --quiet --scope -p MemoryMax="${mib}M" -p MemorySwapMax=0 -- \
  bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" \
  "${mounts[@]}" --bind "$out" "$out" --chdir "$out" --tmpfs /tmp --setenv TMPDIR /tmp --setenv PYTHONPATH "" -- \
  /usr/bin/python3 "$script" "$exe" "$capture" "$pack" "$out" "$pin" --shared "$gn/full-v1/shared" --slots "$slots" \
  --pairs 5 --histories "$ids" --history-sha "$idpin" --layout "$layout" --prompt-only --long-panel --positions 64 --host "$mib" "${flags[@]}"
