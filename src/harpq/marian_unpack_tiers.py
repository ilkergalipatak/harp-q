"""Matched continuation costs by source. Rounds are repeated measurements, not new texts."""
import numpy as np

from .marian_band_cache import FILE, RAM, GPU

LABELS=('gpu','ram_no_file','one_to_three_files','four_to_six_files')


def groups(tiers):
    if not tiers or len(tiers)%6 or any(t not in (FILE,RAM,GPU) for t in tiers):
        raise ValueError('incomplete six-layer source trace')
    out=[]
    for i in range(6,len(tiers),6):
        row=tiers[i:i+6];n=row.count(FILE)
        out.append((1 if RAM in row else 0) if not n else (2 if n<=3 else 3))
    return out


def summarize(docs,bins,eager,fused):
    unique,ix=np.unique(docs,return_inverse=True);n=len(docs)
    if (not n or len(bins)!=n or len(eager)!=2 or len(fused)!=2
            or any(len(v)!=n for v in (*eager,*fused))):
        raise ValueError('two complete matched traversals required')
    # [doc, no/any file, n distinct positions / round 0 saving / round 1 saving]
    agg=np.zeros((len(unique),2,3),dtype='i8');by=[[] for _ in LABELS]
    for i,seg in enumerate(bins):
        for g,e0,e1,f0,f1 in zip(seg,eager[0][i],eager[1][i],fused[0][i],fused[1][i],strict=True):
            if g not in range(4) or min(e0,e1,f0,f1)<=0:raise ValueError('invalid matched observation')
            agg[ix[i],int(g>=2)]+=(1,e0-f0,e1-f1)
            by[g].append((ix[i],e0,e1,f0,f1))
    detail={};et=ft=0
    for name,rows in zip(LABELS,by):
        cnt=len(rows);d=len({r[0] for r in rows});cell=dict(positions=cnt,documents=d,support=cnt>=200 and d>=32)
        if rows:
            a=np.asarray(rows,dtype='i8');e=a[:,1:3];f=a[:,3:5];et+=int(e.sum());ft+=int(f.sum())
            cell.update(round_saving_ms=((e-f).mean(axis=0)/1e6).tolist(),eager_mean_ms=float(e.mean()/1e6),
                        fused_mean_ms=float(f.mean()/1e6),eager_p95_ms=float(np.quantile(e/1e6,.95)),
                        fused_p95_ms=float(np.quantile(f/1e6,.95)))
        detail[name]=cell
    total=agg.sum(0);counts=total[:,0];ndoc=np.count_nonzero(agg[:,:,0],axis=0)
    result=dict(bins=detail,positions=int(counts.sum()),eager_total_ns=et,fused_total_ns=ft,
                no_any_positions=counts.tolist(),no_any_documents=ndoc.tolist(),
                direction='insufficient_support',ci95=None,ms_any_minus_no_file=None)
    if counts.min()<=0:return result
    def effect(v):
        means=v[...,1:]/v[...,:1]/1e6
        return means[...,1,:]-means[...,0,:]
    rounds=effect(total);result.update(ms_any_minus_no_file=float(rounds.mean()),rounds_ms=rounds.tolist())
    if min(counts)<200 or min(ndoc)<32:return result
    draws=np.random.default_rng(620432).integers(0,len(unique),(5000,len(unique)))
    sample=agg[draws].sum(axis=1)
    if not np.all(sample[:,:,0]):raise ValueError('interaction undefined for a registered bootstrap draw')
    ci=np.quantile(effect(sample).mean(axis=1),[.025,.975])
    result.update(ci95=ci.tolist(),direction=('greater_with_file' if min(rounds)>0 and ci[0]>0 else
                  'less_with_file' if max(rounds)<0 and ci[1]<0 else 'inconclusive'))
    return result
