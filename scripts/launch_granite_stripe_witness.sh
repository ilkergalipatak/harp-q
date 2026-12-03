#!/usr/bin/env bash
# Run from a fresh sibling of rtn-wire-v1, with the named sources copied in.
set -eCuo pipefail
out=$(dirname "$(realpath "$0")")
study=$(dirname "$out")
r=$(dirname "$(dirname "$study")")
py="$r/model-venv/bin/python"
bank="$study/rtn-wire-v1"
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
export PYTHONPATH="$out/src:$study/last-language.BmboXQ/code/scripts"
cd "$out"
sha256sum granite_stripe_witness.py src/harpq/granite_stripe_fetch.py GRANITE_STRIPE_WITNESS.md launch_granite_stripe_witness.sh > source.sha256
"$py" granite_stripe_witness.py build "$bank" "$out" > build.json
pin=$("$py" -c 'import json; print(json.load(open("build.json"))["pin"])')
for mode in intact gap corrupt base; do
    "$py" granite_stripe_witness.py "$mode" "$bank" "$out" "$pin" > "$mode.json"
done
"$py" - <<'PY' > report.json
from pathlib import Path
from hashlib import sha256
import json
def read(n): return json.loads(Path(n+".json").read_bytes())
def need(ok):
    if not ok: raise ValueError("failed stripe audit")
b=read("build"); summary={}
need(b["pin"]==sha256(Path("stripe.idx").read_bytes()).hexdigest())
for name in ("base","intact","gap"):
    v=read(name); p=v["projections"]
    need(v["hashes"]==b["reference"][name] and v["index_bytes"]==2048)
    rows=[[],[]] if name=="base" else [[0,2,5,7],[0,2,5,7]]
    if name=="gap":rows[0]=[0,2,5]
    for q,ids,frame,payload in zip(p,rows,(36864,20480),(32768,16384),strict=True):
        need(q["rows"]==ids and q["optional_h2d"]==len(ids)*payload)
        need(q["optional_ranges"]==[[r*frame,frame] for r in ids])
    summary[name]={"base_file":sum(q["base_file"] for q in p),"base_h2d":sum(q["base_h2d"] for q in p),
        "suffix_file":sum(n for q in p for _,n in q["optional_ranges"]),"suffix_h2d":sum(q["optional_h2d"] for q in p),
        "suffix_calls":sum(map(len,rows)),"output_sha":v["hashes"][-1]}
need(len({s["output_sha"] for s in summary.values()})==3 and read("corrupt")=={"selected_corruption_rejected":True})
print(json.dumps(dict(admitted=True,cases=summary,index_bytes=2048,offline_stage_bytes=b["offline_stage_bytes"],
    gpu=read("intact")["gpu"]),sort_keys=True))
PY
cat report.json
