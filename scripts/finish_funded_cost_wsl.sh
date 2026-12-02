#!/usr/bin/env bash
# Post-run only: the oracle receives hashed token IDs, never candidate logits.
set -euo pipefail
umask 077
r=$1;d=$2;live="$r/mistral-live-funded-v1";s="$d/src";py="$r/model-venv/bin/python"
export PYTHONPATH="$s/src:$s/scripts" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
cd "$d"
pin=$("$py" -c '
import json,numpy as np
from pathlib import Path
from hashlib import sha256
h=[]
for row in (0,32):
    histories=[]
    for cap in (2,4):
        for mode in ("plain","ahead"):
            p=Path(f"x-{row}-{cap}-{mode}");d=json.loads((p/"result.json").read_text());histories.append(d["tokens"])
            assert len(d["tokens"])==27 and d["tokens"][16:]==d["generated"][:-1]
            assert sha256((p/"scores.npy").read_bytes()).hexdigest()==d["output"]
    assert all(x==histories[0] for x in histories)
    h.append(histories[0])
b=np.asarray(h,"<i8").tobytes()
with Path("histories.i64").open("xb") as f:f.write(b)
print(sha256(b).hexdigest())')
bash "$s/scripts/run_live_funded_oracle_wsl.sh" "$r" "$d" oracle "$pin" >oracle.log 2>&1
"$py" "$s/scripts/audit_funded_cost.py" "$d" "$live" --out cost.json >cost.log 2>&1
for arm in ladder ladder-gate;do
    bash "$s/scripts/run_seven_gains_wsl.sh" "$arm" "$r" "$d" >"$arm.log" 2>&1
done
read -r score _ < <(sha256sum ladder/result.json)
bash "$s/scripts/run_seven_gains_wsl.sh" ladder-op "$r" "$d" "$score" >ladder-op.log 2>&1
"$py" "$s/scripts/audit_leaf_ladder.py" "$d" "$r/mistral-seven-gains-v1" "$r/mistral-external-history-v1" \
    "$r/mistral-w4-activation-v1" "$r/mistral-learned-bands-v1" "$r/mistral-ffn-floor-v1" --out quality.json >quality.log 2>&1
