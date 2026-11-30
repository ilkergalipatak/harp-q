"""Single-reference corpus chrF2; case-sensitive, no whitespace, effective order."""
from collections import Counter
import numpy as np


def stats(hyp, ref):
    """Return integer sufficient statistics; clip matches separately per segment."""
    hyp, ref = ("".join(x.split()) for x in (hyp,ref))
    rows = []
    for order in range(1,7):
        def grams(text):
            return Counter(text[i:i+order] for i in range(len(text)-order+1))
        h,r=grams(hyp),grams(ref)
        rows.append([sum(h.values()) if r else 0,sum(r.values()),sum((h & r).values())])
    return np.asarray(rows,dtype="i8")


def score(totals):
    totals=np.asarray(totals)
    if totals.shape[-2:]!=(6,3):
        raise ValueError("six character orders required")
    h,r,m=np.moveaxis(totals,-1,0)
    valid=(h>0)&(r>0)
    n=np.maximum(1,valid.sum(-1))
    p=((m/np.maximum(h,1))*valid).sum(-1)/n
    q=((m/np.maximum(r,1))*valid).sum(-1)/n
    denom=4*p+q
    return 500*p*q/np.where(denom==0,1,denom)


def paired_chrf(docs,a,b):
    """Bootstrap complete documents, with paired draws shared across all arms."""
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape or not docs or a.shape!=(len(docs),6,3):
        raise ValueError("unpaired chrF2 statistics")
    unique,index=np.unique(docs,return_inverse=True)
    n=len(unique)
    draws=np.random.default_rng(620411).integers(0,n,(5000,n))
    counts=np.stack([np.bincount(row,minlength=n) for row in draws])
    def boot(rows):
        groups=np.zeros((n,6,3),dtype="i8")
        np.add.at(groups,index,rows)
        return score((counts@ groups.reshape(n,18)).reshape(-1,6,3))
    reps=boot(a)-boot(b)
    return dict(difference=float(score(a.sum(0))-score(b.sum(0))),lower95=float(np.quantile(reps,.05)))
