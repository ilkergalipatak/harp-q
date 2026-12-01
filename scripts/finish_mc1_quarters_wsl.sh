#!/usr/bin/env bash
# One-shot continuation of the registered GPU-0 run. No downloads, retries or prompt redraws.
set -euo pipefail -C
umask 077
[[ $# == 12 ]] || { echo "usage: bash $0 PY QUAL DOWN CONFIRM LANG ROOT SWAP PACKS SHARED CRC KERNEL CLOCK_SOURCE_SHA" >&2; exit 2; }
py=$1 q=$2 down=$3 confirm=$4 lang=$5 root=$6 swap=$7 packs=$8 shared=$9
crc=${10} kernel=${11} source_pin=${12}
[[ "$q" == "$down/static-mc1-v1/external-v1/physical-v1/quarters-v1" ]]
cd "$q/audit-src"
export PYTHONPATH="$PWD/src:$PWD/scripts"
mapfile -t periods < <("$py" -c 'from harpq.mc1_quarter import cases;print("\n".join(t for t,*_ in cases()))')
[[ ${#periods[@]} == 48 ]]
for tag in "${periods[@]}"; do
  for n in scope-start scope-end stream result; do test -s "$q/$tag/$n.json"; done
done
clock="$q/clock-v1"
test ! -e "$clock"
test ! -e "$q/verified.json"
(cd "$q"; sha256sum worker.tgz g*-q*/{result,scope-start,scope-end,stream}.json > receipts.sha256)
pin=$(sha256sum "$q/receipts.sha256" | cut -d' ' -f1)
"$py" scripts/audit_mc1_quarter.py "$q" "$down/replicate-midpoint-v1" "$confirm" "$lang" "$pin" > "$q/qualification.pending.json"
ln "$q/qualification.pending.json" "$q/verified.json"
qpin=$(sha256sum "$q/verified.json" | cut -d' ' -f1)
(cd "$q"; tar czf replay.tgz worker.tgz audit.tgz receipts.sha256 verified.json g*-q*/{result,scope-start,scope-end,stream}.json g*-q*/own.npz g*-oracle-*/issued.npz)
eligible=$("$py" -c 'import json,sys;print(len(json.load(open(sys.argv[1]))["eligible_pairs"]))' "$q/verified.json")
echo "qualified pairs: $eligible / 16; receipt $pin report $qpin"
if [[ "$eligible" == 0 ]]; then echo 'no eligible clocks'; exit 0; fi
(cd "$q"; echo "$source_pin  clock-input.tgz" | sha256sum -c -)
mkdir "$clock"
cp -a "$q/audit-src" "$clock/src"
cp "$q/leaf-queue.so" "$q/rows.sha" "$clock/"
cp "$q/clock-input.tgz" "$clock/clock-source.tgz"
tar xzf "$clock/clock-source.tgz" -C "$clock/src"
cd "$clock/src"
export PYTHONPATH="$PWD/src:$PWD/scripts"
"$py" scripts/launch_qcompact.py down-free4 "$root" "$clock" "$swap" "$lang" "$packs" "$shared" "$crc" "$kernel" \
  --down-study "$down" --quality-panels "$confirm/panels/ids.npy" "$confirm/second-source-score-v1/panels/ids.npy" \
  --mc1-quarters --mc1-quarter-clock "$qpin"
(cd "$clock"; sha256sum clock-source.tgz g*-c*/{result,scope-start,scope-end,stream}.json > receipts.sha256)
cpin=$(sha256sum "$clock/receipts.sha256" | cut -d' ' -f1)
"$py" scripts/audit_mc1_quarter_clock.py "$clock" "$q" "$down/replicate-midpoint-v1" "$confirm" "$lang" "$qpin" "$cpin" "$source_pin" > "$clock/audit.pending.json"
ln "$clock/audit.pending.json" "$clock/verified.json"
(cd "$clock"; tar czf replay.tgz clock-source.tgz receipts.sha256 verified.json g*-c*/{result,scope-start,scope-end,stream}.json g*-c*/own.npz; sha256sum receipts.sha256 verified.json replay.tgz)
make test PYTHON="$py" > "$clock/linux-tests.log" 2>&1
