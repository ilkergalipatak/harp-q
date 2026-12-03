#!/usr/bin/env bash
# Derive evidence from sealed clocks. Never time an arm by accident during replay.
set -euo pipefail
export CL="$PWD" OX="$(dirname "$PWD")"
test "$(dirname "$OX")" = "${PC:?}"
export PYTHONPATH="$CL:$OX:$PC:$PYTHONPATH"
set -C
case "$1" in
 phases) "$py" "$WV/analyze_rolling_phases.py" > phases.json ;;
 external)
   sha256sum -c --quiet execution.sha256
   "$py" external_group_lookahead.py cold-launch ;;
 summary)
   if test -f external/report.json; then "$py" "$WV/analyze_wave_external.py" > external-phases.json; fi
   "$py" "$PC/summarize_default_panel.py" > summary.json ;;
 replay)
   sha256sum -c --quiet execution.sha256
   "$py" fault_down_loan.py --cold | cmp faults.json -
   "$py" cold_loan_panel.py witness | cmp witness.json -
   "$py" cold_loan_panel.py clock | cmp report.json -
   "$py" "$WV/analyze_rolling_phases.py" | cmp phases.json -
   if test -d external; then
     "$py" external_group_lookahead.py cold-audit | cmp external/report.json -
     "$py" "$WV/analyze_wave_external.py" | cmp external-phases.json -
   fi
   "$py" "$PC/summarize_default_panel.py" | cmp summary.json - ;;
 *) exit 2 ;;
esac
