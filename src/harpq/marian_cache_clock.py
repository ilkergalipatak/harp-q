"""Matched Marian clocks; the paired sampling unit is a document, not a token."""
import numpy as np


def timed_decoder(step,calls,sync,now):
    def measured(token):
        begin=now()
        result=step(token)
        sync()
        calls.append([begin,now()])
        return result
    return measured


def order(period):
    if type(period) is not int or not 0<=period<9:
        raise ValueError("expected period 0..8")
    return ("zero","narrow","wide")[(period//3+period%3)%3]


def visits(rows,period):
    order(period)
    if len(rows)!=256:raise ValueError("expected the full WMT panel")
    return rows[:2], rows[::-1] if period//3==1 else rows


def policy_schedule(period):
    """Two matched rounds: both arms see the same panel order within a round."""
    if type(period) is not int or not 0 <= period < 4:
        raise ValueError("expected policy period 0..3")
    return ("wide", "folded", "folded", "wide")[period], period >= 2


def policy_cost(folded, wide, docs, *, teacher):
    """Paired D/F means. Count one free request or one matched teacher continuation."""
    n=len(docs)
    if not n or any(len(arm)!=2 or any(len(run)!=n for run in arm) for arm in (folded,wide)):
        raise ValueError("two complete rounds per policy required")
    if teacher and any(len(row[2])!=len(folded[0][i][2])
                       for run in (*folded,*wide) for i,row in enumerate(run)):
        raise ValueError("teacher positions changed")
    keys,ix=np.unique(docs,return_inverse=True)
    def summarize(arm):
        sums=np.zeros(len(keys),dtype=np.int64)
        rounds=[]; pooled=[]
        for run in arm:
            rows=[np.asarray(row[2] if teacher else [row[0]],dtype=np.int64) for row in run]
            values=np.concatenate(rows)
            if not len(values) or min(values)<=0:raise ValueError("invalid clocks")
            np.add.at(sums,ix,[v.sum() for v in rows])
            rounds.append(values.mean())
            pooled.append(values)
        x=np.concatenate(pooled)/1e6
        return (dict(mean_ms=float(x.mean()),p50_ms=float(np.median(x)),
                     p95_ms=float(np.quantile(x,.95)),samples=len(x)),sums,np.asarray(rounds))
    f,fs,fr=summarize(folded);w,ws,wr=summarize(wide)
    draws=np.random.default_rng(620429).integers(0,len(keys),(5000,len(keys)))
    denom=fs[draws].sum(axis=1)
    if min(denom)<=0:raise ValueError("no positions in document draw")
    ci=np.quantile(ws[draws].sum(axis=1)/denom,[.025,.975])
    ratios=wr/fr
    label=("slower" if ci[0]>1 and min(ratios)>1 else
           "faster" if ci[1]<1 and max(ratios)<1 else "inconclusive")
    return dict(wide=w,folded=f,mean_ratio=w["mean_ms"]/f["mean_ms"],
                mean_delta_ms=w["mean_ms"]-f["mean_ms"],round_ratios=ratios.tolist(),
                ratio_ci95=ci.tolist(),classification=label)


def validate_sample(x,n):
    begin,end,calls=x["begin"],x["end"],x["calls"]
    if (type(begin) is not int or type(end) is not int or not 0<begin<end or n<1 or len(calls)!=n):
        raise ValueError("incomplete sentence interval")
    prev=begin;ns=[]
    for lo,hi in calls:
        if type(lo) is not int or type(hi) is not int or not prev<=lo<hi<=end:
            raise ValueError("invalid decoder interval")
        ns.append(hi-lo);prev=hi
    return end-begin,calls[0][1]-begin,ns[1:]


def compare(base,arm,docs):
    """Three repeats in canonical sentence order; each entry (sentence, TTFT, ITLs)."""
    n=len(docs);unique,idx=np.unique(docs,return_inverse=True)
    if (not n or len(base)!=3 or len(arm)!=3 or any(len(x)!=n for x in (*base,*arm))
            or any(len(base[0][i][2])!=len(x[i][2]) for x in (*base,*arm) for i in range(n))):
        raise ValueError("unmatched populations")
    draws=np.random.default_rng(620429).integers(0,len(unique),(5000,len(unique)))
    out={}
    for k,name in enumerate(("sentence","first_id","continuation")):
        def stats(runs):
            per_doc=np.zeros(len(unique),"f8")
            totals=[];all_runs=[]
            for rows in runs:
                groups=[np.asarray(r[k] if k==2 else [r[k]],dtype="i8") for r in rows]
                all_values=np.concatenate(groups)
                if not len(all_values) or np.any(all_values<=0):raise ValueError("invalid clock")
                np.add.at(per_doc,idx,[a.sum() for a in groups])
                totals.append(all_values.sum());all_runs.append(all_values)
            x=np.concatenate(all_runs)/1e6
            return dict(mean_ms=float(x.mean()),p95_ms=float(np.quantile(x,.95))),np.asarray(totals),per_doc,len(x)
        b,br,bd,count=stats(base);a,ar,ad,_=stats(arm)
        denom=bd[draws].sum(1)
        if min(denom)<=0:raise ValueError("empty document draw")
        upper=float(np.quantile(ad[draws].sum(1)/denom,.95))
        mean=a["mean_ms"]/b["mean_ms"];tail=a["p95_ms"]/b["p95_ms"];rounds=ar/br
        out[name]=dict(zero=b,cached=a,mean_ratio=mean,p95_ratio=tail,upper95_ratio=upper,
                       samples_per_arm=count,round_ratios=rounds.tolist(),
                       meets_threshold=bool(mean<=.95 and tail<=1.02 and upper<1 and np.all(rounds<1)))
    out.update(docs=len(unique),sentences=n,repeats=3)
    out["pass"]=all(out[k]["meets_threshold"] for k in ("sentence","continuation"))
    return out
