#!/usr/bin/env bash
# Run two post-hoc untimed workers only after the registered study has finished.
set -euo pipefail -C
umask 077
[[ $# == 12 ]] || { echo 'need PY QUAL DOWN CONFIRM LANG ROOT SWAP PACKS SHARED CRC KERNEL SOURCE_SHA' >&2; exit 2; }
py=$1 q=$2 down=$3 confirm=$4 lang=$5 root=$6 swap=$7 packs=$8 shared=$9
crc=${10} kernel=${11} sha=${12}
[[ "$q" == "$down/static-mc1-v1/external-v1/physical-v1/quarters-v1" ]]
work="$q/cutoff-probe-v1"
test ! -e "$work"
"$py" -c 'import json,sys;from pathlib import Path
q=Path(sys.argv[1]);r=json.loads((q/"verified.json").read_text())
if r["scope_count"]!=48:raise ValueError("incomplete qualification")
if r["eligible_pairs"]:
    c=json.loads((q/"clock-v1/verified.json").read_text())
    if c["eligible_pairs"]!=r["eligible_pairs"] or len(c["periods"])!=4*len(r["eligible_pairs"]):
        raise ValueError("incomplete clocks")' "$q"
(cd "$q"; echo "$sha  probe-input.tgz" | sha256sum -c -)
mkdir "$work"; cp -a "$q/src" "$work/src"
cp "$q/leaf-queue.so" "$q/rows.sha" "$work/"
cp "$q/probe-input.tgz" "$work/probe-source.tgz"
tar xzf "$work/probe-source.tgz" -C "$work/src"
cd "$work/src"; export PYTHONPATH="$PWD/src:$PWD/scripts"
"$py" scripts/audit_mc1_quarter_probe.py --help >/dev/null
"$py" -m unittest discover -s tests -p test_mc1_quarter_probe.py
"$py" scripts/launch_qcompact.py down-free4 "$root" "$work" "$swap" "$lang" "$packs" "$shared" "$crc" "$kernel" \
  --down-study "$down" --quality-panels "$confirm/panels/ids.npy" "$confirm/second-source-score-v1/panels/ids.npy" \
  --mc1-quarters --mc1-quarter-probe
(cd "$work"; sha256sum probe-source.tgz g*-q*/{result,scope-start,scope-end,stream}.json > receipts.sha256)
pin=$(sha256sum "$work/receipts.sha256" | cut -d' ' -f1)
args=("$work" "$q/prefix-12" "$lang" "$pin" "$sha")
"$py" scripts/audit_mc1_quarter_probe.py "${args[@]}" > "$work/cpu-report.json"
"$py" scripts/audit_mc1_quarter_probe.py "${args[@]}" --cross-on-gpu > "$work/gpu-report.json"
(cd "$work"; tar czf replay.tgz receipts.sha256 probe-source.tgz cpu-report.json gpu-report.json g*-q*/{result,scope-start,scope-end,stream}.json g*-q*/{own,selector}.npz g*-oracle-*/issued.npz; sha256sum receipts.sha256 cpu-report.json gpu-report.json replay.tgz)
