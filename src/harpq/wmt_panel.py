"""Document-balanced WMT confirmation selection; no scores enter this module."""
from collections import defaultdict
from hashlib import sha256
import numpy as np


def select(rows, encode, take=256, min_docs=32):
    def key(prefix, value):
        return sha256((prefix+str(value)).encode()).digest(), str(value)
    n = dict(total=len(rows), bad=0, empty=0, duplicate=0, overlength=0, eligible=0)
    docs = defaultdict(list)
    srcs, tgts, ids = set(),set(),set()
    for row in sorted(rows, key=lambda r: str(r["segment_id"])):
        ident = str(row["segment_id"])
        if (not ident or ident in ids or row["lp"]!="en-de_DE" or type(row["is_bad_source"])!=bool
                or not str(row["document_id"]) or row["document_id"] is None):
            raise ValueError("unexpected WMT row identity")
        ids.add(ident)
        if row["is_bad_source"]:
            n["bad"] += 1
            continue
        s,t = row["source"].strip(),row["target"].strip()
        if not s or not t:
            n["empty"] += 1
            continue
        if s in srcs or t in tgts:
            n["duplicate"] += 1
            continue
        srcs.add(s); tgts.add(t)
        a,b = encode(s,False),encode(t,True)
        if max(len(a),len(b))>512:
            n["overlength"] += 1
            continue
        doc = str(row["document_id"])
        docs[doc].append(dict(id=ident, doc=doc, domain=row["domain"], src=a, tgt=b, target=t))
        n["eligible"] += 1
    if len(docs)<min_docs or n["eligible"]<take or take<1:
        raise ValueError("insufficient documents or segments; do not substitute")
    order=sorted(docs,key=lambda d:key("harpq-wmt-doc-v1:",d))
    for group in docs.values():
        group.sort(key=lambda r:key("harpq-wmt-seg-v1:",r["id"]))
    panel=[docs[d][j] for j in range(max(map(len,docs.values()))) for d in order if j<len(docs[d])]
    return panel[:take],n


def paired(docs, tokens, loss_a, loss_b):
    lens,a,b = [np.asarray(v,dtype="f8") for v in (tokens,loss_a,loss_b)]
    if (not docs or any(x.shape!=(len(docs),) for x in (lens,a,b)) or np.any(lens<=0)
            or not np.isfinite([lens,a,b]).all()):
        raise ValueError("invalid document score arrays")
    unique,idx=np.unique(docs,return_inverse=True)
    w=np.bincount(idx,weights=lens);d=np.bincount(idx,weights=a-b)
    draws=np.random.default_rng(620411).integers(0,len(w),(5000,len(w)))
    reps=d[draws].sum(1)/w[draws].sum(1)
    mean=float(d.sum()/w.sum());upper=float(np.quantile(reps,.95))
    return dict(documents=len(w),delta_nll=mean,upper95_nll=upper,ppl_ratio=float(np.exp(mean)),
                upper95_ppl_ratio=float(np.exp(upper)),sentence_wins=int((a<b).sum()))
