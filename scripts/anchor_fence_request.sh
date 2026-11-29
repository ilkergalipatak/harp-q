#!/usr/bin/env bash
# One real source-isolated request; run from the WSL source checkout with the offline GPU environment.
set -euo pipefail
if [[ $# != 7 ]]; then
  echo "usage: bash scripts/anchor_fence_request.sh NAME {2|4} ROW {4|32} {own|common} {block|fence} {clock|scores}" >&2
  exit 2
fi
name=$1; gib=$2; row=$3; horizon=$4; mode=$5; arm=$6; evidence=$7
[[ $name =~ ^[[:alnum:]][[:alnum:]-]*$ && $gib =~ ^(2|4)$ && $row =~ ^[01]$ &&
   $horizon =~ ^(4|32)$ && $mode =~ ^(own|common)$ && $arm =~ ^(block|fence)$ && $evidence =~ ^(clock|scores)$ ]]
: "${FENCE_ROOT:?}" "${FENCE_PY:?}" "${FENCE_CAL:?}" "${FENCE_SHARED:?}" "${FENCE_PACKS:?}"
: "${FENCE_QUALITY:?}" "${FENCE_TABLE:?}" "${FENCE_CRC:?}" "${FENCE_FUSED:?}"
: "${FENCE_BF16_DIR:?}" "${FENCE_GGUF_DIR:?}" "${FENCE_LOCKS:?}"
[[ $FENCE_ROOT == /* && $FENCE_PY == /* && -x $FENCE_PY && -O $FENCE_ROOT &&
   $(stat -c %a "$FENCE_ROOT") == 700 && ! -L $FENCE_ROOT ]]
out="$FENCE_ROOT/$name"
[[ ! -e $out && ! -L $out && -d $FENCE_BF16_DIR && -d $FENCE_GGUF_DIR && -d $FENCE_LOCKS ]]
opts=(--auth-workers 4)
if [[ $arm == fence ]]; then opts+=(--fenced-upload); fi
if [[ $evidence == scores ]]; then opts+=(--score-evidence "$out/logits"); fi
exec systemd-run --user --quiet --scope -p "MemoryMax=${gib}G" -p MemorySwapMax=0 -- \
  bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc \
  --tmpfs "$FENCE_BF16_DIR" --tmpfs "$FENCE_GGUF_DIR" --bind "$FENCE_ROOT" "$FENCE_ROOT" \
  --bind "$FENCE_LOCKS" "$FENCE_LOCKS" -- "$FENCE_PY" -u scripts/measure_anchor_wire.py \
  "$FENCE_CAL" 65a0cce941bad73970f0064a783f4d0de787d42fcf3c025faf6a844c8ddbf023 "$row" "$horizon" "$mode" "$gib" "$out" \
  "$FENCE_PY" -u scripts/anchor_wire_harp.py "$FENCE_SHARED" "$FENCE_PACKS" "$FENCE_QUALITY" "$FENCE_TABLE" \
  "$FENCE_CRC" "$FENCE_FUSED" "$out/model.json" "$gib" "$mode" "$FENCE_BF16_DIR" "$FENCE_GGUF_DIR" "${opts[@]}" </dev/null
