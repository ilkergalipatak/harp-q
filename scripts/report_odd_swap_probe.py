"""CPU reconciliation of G34 raw paired observations. No token IDs necessary."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
try:
    from odd_swap_probe import summarize
except ImportError:
    from harpq.odd_swap_probe import summarize


def report(w):
    r=json.loads((w/"receipt.json").read_text())
    def arr(k):
        p=w/(k+".npy")
        if sha256(p.read_bytes()).hexdigest()!=r["arrays"][k]: raise ValueError("changed "+k)
        return np.load(p,allow_pickle=False)
    cases,s,x,f=arr("cases"),arr("sse"),arr("all_nll"),arr("full_nll")
    assert len(set(map(tuple,cases)))==len(cases)==73 and r["comparisons"]==73584
    assert s.shape==(73,63,16) and x.shape==(74,16,63) and x.min()>=0
    assert np.isfinite(f).all() and abs(x[0]-f).max()==r["null_err"]<5e-5
    assert set(r["witness_errors"])=={"1","13"} and max(r["witness_errors"].values())<5e-5
    assert all(r[k]==v for k,v in dict(cap=229462016,odd_price=1101824,layers=32,common=227,
                                       targets=1008,input_file="3cc4bb6201e2f12c87e490ed4b51bf6e4bca0eb340c9b0423c6207e485894778").items())
    rows=summarize(cases.tolist(),s,(x[1:]-x[:1]).transpose(0,2,1))
    with (w/"swaps.csv").open("x",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    def group(a):
        return dict(cases=len(a),local_better_means=sum(z["mean_sse"]< -1e-8 for z in a),
            opposite_means=sum(z["opposite_mean"] for z in a),
            pairs_with_opposite=sum(z["opposite"]>0 for z in a),
            local_better=sum(z["local_better"] for z in a),opposite=sum(z["opposite"] for z in a),
            neutral=sum(z["nll_tie_given_better"] for z in a))
    totals={k:group([z for z in rows if z["layer"]==int(k)]) for k in ("1","13")}
    rec=dict(total=group(rows),by_layer=totals,table=sha256((w/"swaps.csv").read_bytes()).hexdigest(),
        receipt=sha256((w/"receipt.json").read_bytes()).hexdigest())
    with (w/"decision.json").open("x") as out:
        print(json.dumps(rec,sort_keys=True,allow_nan=False),file=out)
    print(json.dumps(rec,sort_keys=True))


if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("work",type=Path)
    if not __debug__: raise RuntimeError("assertions required")
    report(ap.parse_args().work)
