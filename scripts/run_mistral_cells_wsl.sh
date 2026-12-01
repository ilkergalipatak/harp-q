#!/usr/bin/env bash
# Existing assets only. Run once per mode, after sealing the candidate pack.
set -euo pipefail
mode=$1; root=$2; study=$3; panel=$4; model=$5; original=$6; crc=$7; maps=$8; py=$9
case "$mode" in control|cells) ;; *) exit 2 ;; esac
src="$study/src"; out="$study/$mode"; cellroot="$study/pack"
extra=(); mounts=()
pin=8f26572dcbc19ce460b1bb396b942a9298ef8402ca619f87109ab9e821dc4fa3
if [[ ${10:-} == down ]]; then
  pin=${HARPQ_DOWN_CELL_PIN:?sealed down pack SHA-256 required}
  [[ "$pin" =~ ^[0-9a-f]{64}$ ]]
  extra+=(--role down)
  if [[ $# == 12 && ${11} == phase ]]; then
    arm=${12}
    [[ "$mode" == cells && ( "$arm" == staticmicro || "$arm" == micro || "$arm" == phase16 || "$arm" == prompt16 ) ]] || exit 2
    sub="$study/static-mc1-v1/phase16-v1"; src="$sub/src"; out="$sub/$arm"
    extra+=(--phase-policy "$arm")
    if [[ "$arm" == prompt16 ]]; then
      src="$sub/cross-v1/src"; out="$sub/cross-v1/$arm"; mounts+=("$sub/verified.json")
      extra+=(--phase-parent "$sub/verified.json")
    fi
  elif [[ $# == 12 || $# == 13 ]]; then
    key=${11}; chunk=${12}
    [[ "$key" == wiki || "$key" == play ]] && [[ "$chunk" =~ ^[0-7]$ ]] || exit 2
    src="$study/external-v1/src"; out="$study/external-v1/$key-$chunk-$mode"
    if [[ $# == 13 ]]; then
      tag=${13}
      if [[ "$tag" == targets && "$mode" == cells ]]; then
        sub="$study/static-mc1-v1/external-v1/physical-v1/quarters-v1/deployment32-v1/long-reference-v1"
        src="$sub/src"; out="$sub/$key-$chunk-targets"; extra+=(--external-targets)
      else
      [[ "$mode" == cells && ( "$tag" == fixed || ( "$chunk" == 0 && ( "$tag" == dynamic || "$tag" == repeat ) ) ) ]] || exit 2
      sub="$study/static-mc1-v1/external-v1"; src="$sub/src"; out="$sub/$key-$chunk-$tag"
      extra+=(--selector-check "$tag")
      fi
    fi
    seal="$(dirname "$panel")/seal.json"; mounts+=("$seal" "$study/verified.json")
    extra+=(--external "$key" --chunk "$chunk" --seal "$seal" --admission "$study/verified.json")
    if [[ "$key" == play ]]; then extra+=(--second-seal "${HARPQ_SECOND_SEAL:?bound Shakespeare seal required}"); fi
  elif [[ $# != 10 ]]; then exit 2; fi
elif [[ $# == 10 ]]; then
  source_mode=${10}
  case "$source_mode" in control|cells) ;; *) exit 2 ;; esac
  src="$study/cross-v1/src"; out="$study/cross-v1/$mode-$source_mode"
  natural="$study/$source_mode/result.json"; mounts+=("$natural")
  tapes="$study/cross-v1/$source_mode-$source_mode/tapes"
  if [[ "$mode" != "$source_mode" ]]; then mounts+=("$tapes"); fi
  extra+=(--route-source "$source_mode" --tapes "$tapes" --natural "$natural")
fi
test "$(sha256sum "$cellroot/manifest.json" | cut -c1-64)" = "$pin"
mkdir -m 700 "$out" "$out/tmp"
if [[ -n ${tapes:-} && "$mode" == "${source_mode:-}" ]]; then mkdir -m 700 "$tapes"; fi
paths=("$src" "$("$py" -c 'import sys; print(sys.prefix)')" "$root/lib" "$panel" "$model" "$original" "$crc" "$maps")
if [[ "$mode" == cells ]]; then paths+=("$cellroot"); fi
args=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$root" --unshare-net)
for path in "${paths[@]}" "${mounts[@]}"; do args+=(--ro-bind "$path" "$path"); done
args+=(--bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
export TMPDIR="$out/tmp" PYTHONPATH="$src/src:$src/scripts"
systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- \
  bwrap "${args[@]}" --chdir "$src" -- "$py" -u scripts/score_mistral_cells.py \
  "$mode" "$panel" "$model" "$original" "$crc" "$maps" "$cellroot" "$out" "$pin" "${extra[@]}"
