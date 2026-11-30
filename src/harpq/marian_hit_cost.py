"""Descriptive matched teacher-time strata; no imputation or causal attribution."""
from .marian_band_cache import FILE, GPU, LAYERS, RAM


def summarize(cases):
    out={k:[0,set(),[0,0],[0,0]] for k in ('gpu_only','ram_no_file','file')}
    for doc,src,wide,folded in cases:
        n=len(src)//LAYERS
        if (not isinstance(src,bytes) or n<1 or len(src)!=n*LAYERS or max(src)>GPU
                or len(wide)!=2 or len(folded)!=2 or any(len(r)!=n-1 for r in [*wide,*folded])):
            raise ValueError('invalid per-position matched measurements')
        for t in range(1,n):
            tier=src[LAYERS*t:LAYERS*(t+1)]
            key='file' if FILE in tier else ('ram_no_file' if RAM in tier else 'gpu_only')
            rec=out[key];rec[0]+=1;rec[1].add(doc)
            for idx,runs in enumerate((wide,folded)):
                for i,v in enumerate(runs):
                    ns=v[t-1]
                    if type(ns)!=int or ns<=0:raise ValueError('invalid matched interval')
                    rec[2+idx][i]+=ns
    return {k:dict(calls=n,docs=len(docs),descriptive_support=n>=100 and len(docs)>=20,
                   round_ratios=[x/y for x,y in zip(w,f)] if n else None,
                   wide_mean_ms=sum(w)/(2*n*1e6) if n else None,
                   folded_mean_ms=sum(f)/(2*n*1e6) if n else None)
            for k,(n,docs,w,f) in out.items()}
