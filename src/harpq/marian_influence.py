"""Delete-one-document sensitivity; reuse exactly the original paired gates."""
import numpy as np
from .wmt_chrf import paired_chrf
from .wmt_panel import paired


def influence(docs,tokens,loss_a,loss_b,stats_a,stats_b):
    group=np.asarray(docs);unique=np.unique(group)
    if group.ndim!=1 or len(unique)<2:raise ValueError("need at least two documents")
    arrays=[np.asarray(x) for x in (tokens,loss_a,loss_b,stats_a,stats_b)]
    if any(len(x)!=len(group) for x in arrays):raise ValueError("unpaired segments")
    rows=[]
    for d in unique:
        keep=group!=d;labels=group[keep].tolist()
        n,a,b,ha,hb=(x[keep] for x in arrays)
        loss=paired(labels,n,a,b);ch=paired_chrf(labels,ha,hb)
        rows.append((loss["delta_nll"],ch["difference"],loss["upper95_ppl_ratio"],ch["lower95"],
                     loss["upper95_nll"]))
    dl,dc,ur,lc,ul=np.asarray(rows).T
    def bounds(x):return [float(x.min()),float(x.max())]
    return dict(documents=len(unique),delta_nll=bounds(dl),delta_chrf2=bounds(dc),
                upper_ppl_ratio=bounds(ur),lower_chrf2=bounds(lc),upper_nll=bounds(ul),
                direction_wins=int(((dl<0)&(dc>0)).sum()),static_gate=int(((ul<0)&(lc>0)).sum()),
                fp32_gate=int(((ur<=1.01)&(lc>=-1)).sum()))
