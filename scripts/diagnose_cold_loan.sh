#!/usr/bin/env bash
set -euo pipefail
export CL="$PWD" OX="$(dirname "$PWD")"
test "$(dirname "$OX")" = "${PC:?}"
export PYTHONPATH="$CL:$OX:$PC:$PYTHONPATH"
case "$1" in
  coverage) (set -C; "$py" analyze_cold_coverage.py > coverage.json) ;;
  replay) "$py" analyze_cold_coverage.py | cmp coverage.json - ;;
  tests) "$py" -c 'import harpq,os,unittest;harpq.__path__.insert(0,os.getcwd());unittest.main(module=None)' discover -s . -p 'test_cold*.py' ;;
  native15) "$py" admit_cold_native15.py launch ;;
  native15-replay) "$py" admit_cold_native15.py audit | cmp native15/admission.json - ;;
  *) exit 2 ;;
esac
