#!/usr/bin/env bash
# Offline compiled workers only. Run in a fresh context32-v1 child study.
set -euo pipefail
[[ $# == 3 ]] || { echo 'ROOT STUDY PYTHON' >&2; exit 2; }
r=$1; d=$2; py=$3; cd "$d"; src="$d/src"; export PYTHONPATH="$src/src:$src/scripts"
run="$src/scripts/run_granite_live_ready.py"
for b in tight wide; do
  exe=$(sha256sum "$b/build/native/cuda/harpq_granite_full" | cut -c1-64)
  for a in separate paired; do
    "$py" "$run" "$r" "$d" "$b" "$a" "$exe" --lockstep
    sha256sum "$b/$a/scope.json"
  done
done
set -C
sha256sum {tight,wide}/{separate,paired}{-admission.json,/scope.json} > receipts.sha256
pin=$(sha256sum receipts.sha256 | cut -c1-64)
"$py" "$src/scripts/audit_granite_live_ready.py" "$d" "$pin" --lockstep > qualification.json
q=$(sha256sum qualification.json | cut -c1-64); echo "QUALIFIED $q"
for b in tight wide; do
  exe=$(sha256sum "$b/build/native/cuda/harpq_granite_full" | cut -c1-64)
  for i in 0 1 2 3; do
    case "$b:$i" in tight:0|tight:3|wide:1|wide:2) a=separate;; *) a=paired;; esac
    "$py" "$run" "$r" "$d" "$b" "$a" "$exe" --lockstep --period "$i" --qual "$q"
    sha256sum "$b/p$i-$a/scope.json"
  done
done
sha256sum {tight,wide}/p[0-3]-*/scope.json {tight,wide}/p[0-3]-*-admission.json > clock.sha256
pin=$(sha256sum clock.sha256 | cut -c1-64)
"$py" "$src/scripts/audit_granite_live_clock.py" "$d" "$q" "$pin" --lockstep > final.json
sha256sum receipts.sha256 qualification.json clock.sha256 final.json
