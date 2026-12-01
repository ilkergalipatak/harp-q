"""Sealed gate-only overlay for the matched-history developmental worker."""
import json
from .lazy_experts import bound_bytes
from .mistral_gate_scale import GATES

FIT='b75b0894b83bad7d99c876c59ab81631c6af14bf8838bf3d3f15469300c3a85d'
PHYSICAL='0b2cf894d7b3af3279ebc513b62fa7e1ba33e6f8aef7bc430306a6c3e657e879'


def jobs():
    return [(0,'control'),(0,'fit'),(63,'fit'),(63,'control')]


def spans():
    return [(0,16)]+[(j,j+1) for j in range(16,64)]


def fidelity(x,y,ids):
    import numpy as np
    from .mistral_quality import token_losses
    if x.ndim!=2 or x.shape!=y.shape or x.shape[0]!=64 or np.shape(ids)!=(65,):
        raise ValueError('incomplete reference comparison')
    h,r=(token_losses(v[None],ids[None,1:])[0] for v in (x,y))
    rms=np.sqrt(np.mean((x.astype('f8')-y)**2,axis=1))
    mae=float(np.abs(h-r)[16:].mean())
    return dict(suffix_nll_mae=mae,suffix_nll_max_abs=float(np.abs(h-r)[16:].max()),max_logit_rms=float(rms.max()),
                rms_within=int((rms<=.01).sum()),**{'pass':bool(mae<=.01 and (rms<=.01).mean()>=.99)})


def summary(rows):
    import numpy as np
    if set(rows)!={'0','63'}:raise ValueError('both sealed development rows required')
    result={}
    for i,row in rows.items():
        if set(row)!={'fit','control','q4'}:raise ValueError('missing incremental arm')
        f,c,q=(np.asarray(row[k],dtype='f8') for k in ('fit','control','q4'))
        if any(x.shape!=(64,) or not np.isfinite(x).all() or x.min()<0 for x in (f,c,q)):
            raise ValueError('incomplete or invalid target losses')
        result[i]=dict(suffix_delta_nll=float((f-c)[16:].mean()),prefill_delta_nll=float((f-c)[:16].mean()),
                       fit_minus_q4=float((f-q)[16:].mean()),control_minus_q4=float((c-q)[16:].mean()))
    aggregates={k:float(np.mean([v[k] for v in result.values()])) for k in result['0']}
    return {'paired_suffix_targets':96,'rows':result,**aggregates}


def stage_sources(name,arm):
    from .down_generation import DOWNS,dispatch_name
    from .qlang import depth
    if arm not in ('fit','control'):raise ValueError('unknown gate arm')
    root='original';count=depth(name,'full');leaf=name
    if name in GATES:root=arm if arm=='fit' else 'original'
    elif name in DOWNS:
        root='mc1';leaf=dispatch_name(name)
        count=4 if int(name.split('.')[2]) in (1,24,29,30) else 3
    elif name.endswith('.up_proj'):root='group';count=2
    return [(root,f'{leaf}.{s}') for s in range(count)]


def apply_catalog(original,new):
    if set(new)!=GATES or not GATES<=original.keys() or any(
        original[n]['shape']!=m['shape'] or m['shape']!=[14336,4096] or m['size']!=original[n]['size']
        or len(m['sha'])!=4 or m['sha'][:2]==original[n]['sha'][:2] for n,m in new.items()):
        raise ValueError('unexpected gate catalog or unchanged fitted prefix')
    return {**original,**new}


def catalog(path,parent):
    m=json.loads(bound_bytes(path,FIT,65536))
    if (m['format'],m['original'])!=('HQRA0001-gate-scale-v1',parent):
        raise ValueError('wrong calibrated gate provenance')
    return m['matrices']


def check_calls(calls):
    if len(calls)!=49*32:raise ValueError('expected 49 complete gate traversals')
    for j,(i,d,tier,r,h) in enumerate(calls):
        if (i!=j%32 or d!=2 or tier not in ('gpu','ram','disk') or type(r)!=int or type(h)!=int
                or r<0 or h<0 or (r>0)!=(tier=='disk') or (h>0)!=(tier!='gpu')):
            raise ValueError('unexpected gate prefix, order or residency bill')
    return len(calls)
