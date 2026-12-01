#!/usr/bin/env bash
# Isolated prompt-only worker; reference/publisher/old pack and alternate expert banks not visible.
set -euo pipefail
[[ $# == 6 ]] || exit 2
r=$(realpath -e "$1"); ctx=$(realpath -e "$2"); d=$(realpath -e "$3"); panel=$4; b=$5; pin=$6
[[ "$d" == "$r/"* && "$ctx" == "$r/"* && "$panel" =~ ^(regression|confirmation)$ ]] || exit 2
gn=$(dirname "$ctx"); q=$(dirname "$d"); exe="$d/$b/build/native/cuda/harpq_granite_full"
case "$b" in tight) mib=224; slots="$gn/tight16-v1/maps/frequency1.slots";;
  wide) mib=384; slots="$gn/small-cache-v1/maps/frequency2.slots";; *) exit 2;; esac
read -r actual _ < <(sha256sum "$exe"); [[ "$actual" == "$pin" ]]
out="$d/$panel/$b/q-serial"; mkdir -m700 "$out"
ids="$d/$panel/input/prompts.txt"; read -r idpin _ < <(sha256sum "$ids")
script="$d/src/scripts/granite_native_period.py"; pack="$q/pack"
paths=("$r/lib" "$exe" "$script" "$d/compact.idx" "$gn/full-v1/shared" "$pack" "$slots" "$ids")
mounts=(); for x in "${paths[@]}"; do mounts+=(--ro-bind "$x" "$x"); done
systemd-run --user --quiet --scope -p MemoryMax="${mib}M" -p MemorySwapMax=0 -- \
  bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" \
  "${mounts[@]}" --bind "$out" "$out" --chdir "$out" --tmpfs /tmp --setenv TMPDIR /tmp --setenv PYTHONPATH "" -- \
  /usr/bin/python3 "$script" "$exe" "$d" "$pack" "$out" "$pin" --shared "$gn/full-v1/shared" --slots "$slots" \
  --pairs 5 --histories "$ids" --history-sha "$idpin" --layout compact --prompt-only --long-panel --positions 64 --host "$mib"
