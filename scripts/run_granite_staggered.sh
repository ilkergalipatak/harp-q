#!/usr/bin/env bash
# One preregistered pilot, isolated from the seven pairs used in the forecast.
set -euo pipefail
[[ $# == 3 ]] || { echo 'ROOT STUDY PYTHON' >&2; exit 2; }
r=$1; d=$2; py=$3; cd "$d"; src="$d/pilot"
export PYTHONPATH="$src/src:$src/scripts"
run="$src/scripts/run_granite_live_ready.py"; audit="$src/scripts/audit_granite_staggered.py"
set -C
for b in tight wide; do
  exe=$(sha256sum "$b/build/native/cuda/harpq_granite_full" | cut -c1-64)
  for a in serial staggered; do
    "$py" "$run" "$r" "$d" "$b" "$a" "$exe" --staggered
    sha256sum "$b/$a/scope.json"
  done
done
sha256sum {tight,wide}/{serial,staggered}{-admission.json,/scope.json} > receipts.sha256
pin=$(sha256sum receipts.sha256 | cut -c1-64)
"$py" "$audit" "$d" "$pin" > qualification.json
q=$(sha256sum qualification.json | cut -c1-64); echo "QUALIFIED $q"
for b in tight wide; do
  exe=$(sha256sum "$b/build/native/cuda/harpq_granite_full" | cut -c1-64)
  for i in 0 1 2 3; do
    case "$b:$i" in tight:0|tight:3|wide:1|wide:2) a=serial;; *) a=staggered;; esac
    "$py" "$run" "$r" "$d" "$b" "$a" "$exe" --staggered --period "$i" --qual "$q"
    sha256sum "$b/p$i-$a/scope.json"
  done
done
sha256sum {tight,wide}/p[0-3]-*/scope.json {tight,wide}/p[0-3]-*-admission.json > clock.sha256
pin=$(sha256sum clock.sha256 | cut -c1-64)
"$py" "$audit" "$d" "$q" --clock "$pin" > final.json
sha256sum receipts.sha256 qualification.json clock.sha256 final.json
