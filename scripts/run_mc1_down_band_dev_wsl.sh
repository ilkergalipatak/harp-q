#!/usr/bin/env bash
# Two offline GPU quality forwards; do not compete with the matched-history panel.
set -euo pipefail
set -C
if (( $# != 11 )); then
  echo 'usage: WORK WSL_ROOT DOWN PANEL MODEL ORIGINAL CRC MAPS PYTHON STORAGE PRIOR_PANEL_DIR' >&2
  exit 2
fi
work=$1; root=$2; down=$3; panel=$4; model=$5; original=$6; crc=$7; maps=$8; py=$9
storage=${10}; prior=${11}; src="$work/src"
test "${CUDA_VISIBLE_DEVICES:?}" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
test -f "$work/worker.tgz"
test "$(sha256sum "$work/worker.tgz" | cut -c1-64)" = "${HARPQ_DOWN_DEV_SHA:?}"
cd "$src"; export PYTHONPATH="$src/src:$src/scripts"
"$py" -m unittest discover -s tests -p test_mc1_down_bands.py
"$py" scripts/score_mc1_down_band_dev.py --help >/dev/null
echo "$$" > "$work/supervisor.pid"
pid=$(<"$prior/supervisor.pid")
if [[ ! -f "$prior/verified.json" ]]; then
  [[ "$pid" =~ ^[0-9]+$ ]]
  grep -Fq 'run_mc1_decode_panel_wsl.sh' "/proc/$pid/cmdline"
  echo "waiting for live matched-history supervisor $pid"
  tail --pid="$pid" -s 10 -f /dev/null
fi
# No starts after a crash, no polling scores and no dependence on sign of quality difference.
test -s "$prior/verified.json" && test -s "$prior/receipts.sha256" || { echo 'prior job not sealed' >&2; exit 1; }
"$py" -c 'import hashlib,json,sys; from pathlib import Path; p=Path(sys.argv[1]); v=json.loads((p/"verified.json").read_bytes()); assert v["qualification"] and v["quality_gate"]["targets"]==3072 and v["receipts"]==hashlib.sha256((p/"receipts.sha256").read_bytes()).hexdigest()' "$prior"
base=("$src" "$("$py" -c 'import sys; print(sys.prefix)')" "$root/lib" "$panel" "$model" "$original" "$crc" "$maps" "$down/pack" "$down/cells/result.json" "$storage")
for arm in control half; do
  out="$work/$arm"; mkdir -m700 "$out" "$out/tmp"
  args=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$root" --unshare-net)
  for p in "${base[@]}"; do args+=(--ro-bind "$p" "$p"); done
  extra=()
  if [[ "$arm" == half ]]; then
    c="$work/control/result.json"; test -s "$work/control/verified.json"
    args+=(--ro-bind "$c" "$c"); extra+=(--control "$c")
  fi
  args+=(--bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
  export TMPDIR="$out/tmp"
  systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 -- \
    bwrap "${args[@]}" --chdir "$src" -- "$py" -u scripts/score_mc1_down_band_dev.py "$arm" \
      "$panel" "$model" "$original" "$crc" "$maps" "$down/pack" "$out" "$down/cells/result.json" "$storage" "${extra[@]}"
  test -s "$out/verified.json"
done
cd "$work"; sha256sum worker.tgz control/{result,verified}.json half/{result,verified}.json > receipts.sha256
cat half/verified.json
