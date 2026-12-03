#!/usr/bin/env bash
# Read-only replay (no model inference). Fail on a partial or changed receipt.
set -euo pipefail
cd "${WV:?}"; sha256sum -c --quiet execution.sha256
for step in witness clock; do
  out=witness.json; if test "$step" = clock; then out=report.json; fi
  "$py" audit_rolling_ticket.py "$step" | cmp "$out" -
done
"$py" fault_rolling_ticket.py | cmp faults.json -
"$py" analyze_rolling_phases.py | cmp phases.json -
if test -d external; then
  "$py" external_group_lookahead.py wave-audit | cmp external/report.json -
  "$py" analyze_wave_external.py | cmp external-phases.json -
  "$py" audit_wave_copy_probe.py | cmp copy-study.json -
fi
