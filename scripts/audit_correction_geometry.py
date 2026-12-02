"""Verify unchanged logits and quantify held-text local FFN reconstruction on two trajectories."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_ffn_floor import read,load,scope
from audit_live_funded import check
from harpq.correction_geometry import summarize
from harpq.integrity import sha256_file
from harpq.mistral_spec import SHARDS


def audit(d):
    p=d/'correction-geometry-screen';r=json.loads((p/'result.json').read_text())
    q=json.loads((d/'correction-screen/result.json').read_text());scope(r);scope(q)
    check(r['scope']!=q['scope'] and r['inspection']=='SSE0,SSE1,norm2,dot-v1' and
          r['original_shards']=={k:h for k,(_,h) in SHARDS.items()} and all(r[n]==q[n] for n in
          ('manifest','fit','inputs','reference_bytes','routes','pins','catalog','records','book','vbank','maps')),
          'observer changed the original graph')
    w=load(p/'witness.npz',r['witness'],12<<20);ref=load(d/'correction-screen/witness.npz',q['witness'],12<<20)
    check(all(np.array_equal(x,w[k]) for k,x in ref.items()) and
          all(h==sha256_file(p/(k+'.npz')) for k,h in q['pins'].items()),'observer changed ranks or logits')
    rows=read(d/'correction-fit/catalog.json',q['catalog'])['layers'];fit=[rows[str(i)]['fit_ratio'] for i in range(32)]
    return dict(fit_mean=float(np.mean(fit)),fit_wins=int(np.sum(np.array(fit)<1)),held={
        k:summarize(np.stack([w[f'L{i:02d}_{k}_geometry'] for i in range(32)])) for k in ('funded','corrected')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    print(json.dumps(audit(a.root),indent=2,sort_keys=True,allow_nan=False))
