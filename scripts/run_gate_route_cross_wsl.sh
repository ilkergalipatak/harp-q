#!/usr/bin/env bash
# All seven development interventions, sequentially on GPU 0. Do not reuse a cell directory.
set -euo pipefail
(( $# == 13 )) || exit 2
r=$1; run=$2; prior=$3; src=$4; py=$5; panel=$6; model=$7; original=$8; crc=$9
maps=${10}; down=${11}; fit=${12}; witness=${13}
cd "$src"; export PYTHONPATH="$src/src:$src/scripts"
make test PYTHON="$py" > "$run/cpu.log" 2>&1
tail -4 "$run/cpu.log"
"$py" -m harpq.gate_route_cross "$prior" "$run/routes.json"
pin=027d3946e59237ba3958bb802db1732a87032bf02ba786f13a0cf4122e229906
for cell in original-original anchor-anchor table-table table-original original-table table-anchor anchor-table; do
  arithmetic=${cell%-*}; route=${cell#*-}; tape=-
  if [[ $arithmetic != "$route" ]]; then tape="$run/$route-$route/tapes"; fi
  extra=()
  case "$arithmetic" in
    anchor) extra+=("$fit");;
    table) extra+=("$fit" "$prior/pack" "$witness" "$pin");;
  esac
  echo "starting $cell"
  bash scripts/run_gate_table_dev_wsl.sh --cross "$route" "$run/routes.json" "$tape" \
    "$r" "$src" "$run/$cell" "$arithmetic" "$py" "$panel" "$model" "$original" "$crc" "$maps" "$down" "${extra[@]}"
  "$py" -c 'import json,sys;from pathlib import Path;from harpq.gate_route_cross import RAW;from harpq.lazy_experts import bound_bytes
prior,run,arm,donor=Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:];ref=json.loads(bound_bytes(prior/donor/"result.json",RAW[donor],1<<20));v=json.loads((run/"result.json").read_bytes())
if any(v[k]!=ref[k] for k in ("batches","phase_hashes")) or (arm==donor and v["target_losses"]!=ref["target_losses"]):raise ValueError("did not reproduce donor routes or natural NLL")' \
    "$prior" "$run/$cell" "$arithmetic" "$route"
  echo "qualified $cell"
done
cd "$run"; set -C
sha256sum routes.json {original-original,anchor-anchor,table-table,table-original,original-table,table-anchor,anchor-table}/{admission,result}.json > scores.sha256
sha256sum scores.sha256
