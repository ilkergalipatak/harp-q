#!/usr/bin/env bash
# No inference. Recheck the measured cells, phase joins and promotion decision.
set -euo pipefail
cd "${PC:?}"
sha256sum -c --quiet execution.sha256
"$py" profile_parent_copies.py audit | cmp copies.json -
"$py" "$WV/fault_rolling_ticket.py" | cmp faults.json -
"$py" default_ticket_panel.py witness | cmp witness.json -
"$py" default_ticket_panel.py clock | cmp report.json -
"$py" "$WV/analyze_rolling_phases.py" | cmp phases.json -
decision=$("$py" -c 'import json;c=json.load(open("report.json"))["comparisons"];print(int(all(c[k]["pass"] for k in ("base","serial"))))')
if test "$decision" = 1; then
  "$py" external_group_lookahead.py default-audit | cmp external/report.json -
  "$py" "$WV/analyze_wave_external.py" | cmp external-phases.json -
else
  test ! -e external
fi
