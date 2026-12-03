#!/usr/bin/env bash
set -euo pipefail
test "$(dirname "$PWD")" = "${PC:?}"
export PYTHONPATH="$PWD:$PC:$PYTHONPATH"
sha256sum -c --quiet execution.sha256
case "$1" in
  seal) set -C; "$py" audit_cold_prefill.py > report.json ;;
  replay) "$py" audit_cold_prefill.py | cmp report.json - ;;
  test) "$py" -c 'import harpq,os,unittest;harpq.__path__.insert(0,os.getcwd());unittest.main(module=None)' discover -s . -p test_prefill_ownership.py ;;
  *) exit 2 ;;
esac
