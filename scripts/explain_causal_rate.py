"""Post-hoc accounting only. No new policy: bound each parity at the actual chosen counts."""
from pathlib import Path
import json
import numpy as np
from screen_causal_rate import OUT, fixed
from screen_paid_quota import digest


def explain():
    pred=json.loads((OUT/"predict.json").read_bytes())
    if digest(OUT/"causal.npy")!=pred["pin"]:raise ValueError("different scored policy")
    price,fixed_mask,_=fixed()
    causal=np.load(OUT/"causal.npy",allow_pickle=False)
    error=np.load("errors.npy",mmap_mode="r",allow_pickle=False)[:,1024:].transpose(1,0,2)
    observed=json.loads((OUT/"causal-report.json").read_bytes())
    rows=[]
    for p in range(2):
        x=error[:,p::2].reshape(1024,-1).astype("f8")
        m=causal[:,p::2].reshape(x.shape);f=fixed_mask[p::2].ravel()
        c=int(price[p,0]);counts=m.sum(1);n=int(f.sum())
        if not (price[p::2]==c).all():raise ValueError("different prices within parity")
        # Cheapest possible unpaid error at exactly k upgrades is the sum
        # of the smallest (224-k) observed errors. This is not deployable.
        sums=np.column_stack([np.zeros(len(x)),np.sort(x,axis=1).cumsum(1)])
        of=float(sums[:,x.shape[1]-n].sum())
        oc=float(sums[np.arange(len(x)),x.shape[1]-counts].sum())
        sf=float(np.where(f,0.,x).sum());sc=float(np.where(m,0.,x).sum())
        if of>sf+1e-8 or oc>sc+1e-8 or not np.isclose(1-sc/sf,observed["parity"][p]):
            raise ValueError("inconsistent conditional optimum")
        rows.append(dict(parity=p,price=c,fixed_count=n,mean_causal_count=float(counts.mean()),
                         min_count=int(counts.min()),max_count=int(counts.max()),fixed_sse=sf,causal_sse=sc,
                         oracle_at_fixed_counts=of,oracle_at_causal_counts=oc,
                         forced_above_fixed=oc>sf,conditional_vs_fixed=float(oc/sf-1)))
    return rows


if __name__=="__main__":print(json.dumps(explain(),sort_keys=True,allow_nan=False))
