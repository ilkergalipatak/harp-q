"""Frozen WMT source-only Mistral screen. Model workers never receive the 65th ID."""
import json
import numpy as np
from .lazy_experts import bound_bytes

SCREEN='8901b156b86bee78b387858e6bc7e8cdade28912d533eee2d4cc7a2e3ecabb0a'
INPUTS='869d1f53d4031377925f0d49315ab4f9bbc1681f9c68f90461a0186844c99ae7'


def split_ids(rows):
    if (len(rows)!=64 or any(len(r)!=4 for r in rows) or len({r[0] for r in rows})!=64
            or len({r[1] for r in rows})!=64):
        raise ValueError('expected exactly one segment per screen document')
    if any(len(r[3])!=65 or any(type(t)!=int or not 0<=t<32000 for t in r[3]) for r in rows):
        raise ValueError('expected 65 valid Mistral IDs per document')
    ids=np.asarray([r[3] for r in rows],dtype='<i4')
    return ids[:,:64].tobytes(),ids[:,1:].copy()


def source(path):
    return split_ids(json.loads(bound_bytes(path,SCREEN,128<<10)))


def model_ids(path,pin):
    x=np.frombuffer(bound_bytes(path,pin,64*64*4),'<i4').reshape(64,64)
    if x.min()<0 or x.max()>=32000:raise ValueError('invalid worker ID')
    return x.astype(np.int64)


def physical_inputs(path,view):
    if view=='transfer':return model_ids(path,INPUTS)
    if view!='development':raise ValueError('unknown physical cohort')
    from io import BytesIO
    from .physical_cohort import PROMPT_DEV
    ids=np.load(BytesIO(bound_bytes(path,PROMPT_DEV,65536)),allow_pickle=False)
    if ids.shape!=(64,65) or ids.dtype!=np.int64:raise ValueError('development geometry')
    return ids[:,:64]


def q4_schedule():
    return [*range(64),63,0]


def checked_losses(logits,labels):
    from .mistral_quality import token_losses
    a=token_losses(logits[None],labels[None])[0]
    x=logits.astype('f8')
    other=np.logaddexp.reduce(x,axis=1)-x[np.arange(len(x)),labels]
    err=float(np.max(np.abs(a-other)))
    if not err<1e-9:raise ValueError('independent target loss mismatch')
    return a,err


def decision(fit,original,q4):
    scores=[np.asarray(x,dtype='f8') for x in (fit,original,q4)]
    if any(x.shape!=(64,64) or not np.isfinite(x).all() or x.min()<0 for x in scores):
        raise ValueError('require three complete finite document-by-target matrices')
    draws=np.random.Generator(np.random.PCG64(620478)).integers(64,size=(10000,64))
    result={}
    for name,base,margin in zip(('original','q4'),scores[1:],(0.,np.log1p(.01)),strict=True):
        d=(scores[0][:,16:]-base[:,16:]).mean(axis=1)
        mean=float(d.mean());upper=float(np.quantile(d[draws].mean(axis=1),.95,method='linear'))
        result[name]=dict(mean_nll=mean,upper95_nll=upper,relative_ppl_pct=float(100*np.expm1(mean)),
                          upper95_ppl_pct=float(100*np.expm1(upper)),improved_docs=int((d<0).sum()),
                          margin_nll=float(margin),passed=bool(upper<margin))
    return dict(**result,documents=64,paired_decode_targets=3072,advance=all(v['passed'] for v in result.values()))


def check_published_bounds(report):
    """Replay from 192 document means, not the model, labels or per-position loss arrays."""
    from math import expm1,floor,fsum,isclose,isfinite,log1p
    means=report['document_mean_suffix_nll']
    if (set(means)!={'fit','control','q4'} or (report['documents'],report['paired_decode_targets'])!=(64,3072)
            or any(len(v)!=64 or not all(isfinite(x) and x>=0 for x in v) for v in means.values())):
        raise ValueError('missing or invalid document means')
    # Same registered PRNG stream; independent reduction, sorting and interpolation.
    samples=np.random.Generator(np.random.PCG64(620478)).integers(64,size=(10000,64)).tolist()
    flags=[]
    for name,arm,margin in (('original','control',0.),('q4','q4',log1p(.01))):
        delta=[a-b for a,b in zip(means['fit'],means[arm],strict=True)]
        boot=sorted(fsum(delta[i] for i in s)/64 for s in samples)
        t=.95*(len(boot)-1);lo=floor(t)
        ub=boot[lo]+(t-lo)*(boot[lo+1]-boot[lo]);mu=fsum(delta)/64;flags.append(ub<margin)
        expect=dict(mean_nll=mu,upper95_nll=ub,relative_ppl_pct=100*expm1(mu),
                    upper95_ppl_pct=100*expm1(ub),margin_nll=margin)
        actual=report[name]
        if (not all(isclose(actual[k],v,rel_tol=0,abs_tol=1e-10) for k,v in expect.items())
                or actual['passed'] is not flags[-1] or actual['improved_docs']!=sum(v<0 for v in delta)):
            raise ValueError(f'printed {name} statistics disagree with document means')
    if report['advance'] is not all(flags):raise ValueError('joint decision mismatch')
