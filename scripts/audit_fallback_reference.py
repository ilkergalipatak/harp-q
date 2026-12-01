"""Check route-conditioned GPU replays from both raw logits; model prompt reuse separately."""
import argparse,json
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_fallback_history import GPU,read,bound_bytes,verify_admission
from harpq.fallback_history import compare_logits,prompt_union


def audit(root,primary,pins):
    matched=read(root/'matched.json',primary)
    if not matched['qualified']:raise ValueError('uncertified serving runs')
    out={};scopes=set()
    for arm,pin in zip(('ordinary','learned'),pins,strict=True):
        d=root/('ref-'+arm);ref=read(d/'result.json',pin)
        raw=matched['raw'][arm];rr=root/'runs'/arm
        phys=read(rr/'result.json',raw,8<<20);scopes.update([ref['scope'],phys['scope']])
        if (ref['donor'],ref['arm'],ref['physical'],ref['gpu'],ref['bytes'])!=(raw,arm,phys['out'],GPU,5880938496):
            raise ValueError('reference identity')
        verify_admission(GPU,ref['idle'])
        logits=np.load(BytesIO(bound_bytes(d/'logits.npy',ref['ref'],16<<20)),allow_pickle=False)
        with np.load(BytesIO(bound_bytes(rr/'outputs.npz',phys['out'],32<<20)),allow_pickle=False) as z:
            if logits.shape!=(68,32000):raise ValueError('shape')
            stats=compare_logits(z['logits'],logits);union=prompt_union(z['down'][:16])
        if (not np.allclose(stats['rms'],ref['rms'],rtol=1e-12,atol=1e-15) or
            stats['top']!=ref['top'] or stats['passed']!=ref['passed']):
            raise ValueError('replay disagrees')
        turn=ref['turnover'];totals={}
        if set(turn)!={f'{i}-{k}' for k in ('up','down') for i in range(32)}:raise ValueError('route layers')
        for k,q in [('up',59),('down',112)]:
            vals=[turn[f'{i}-{k}'] for i in range(32)]
            if any(type(v)!=int or not 0<=v<=68*q for v in vals):raise ValueError('route count')
            totals[k]=[sum(vals),68*32*q]
        out[arm]=dict(max_rms=max(stats['rms']),top_agreements=sum(stats['top']),
            free_agreements=sum(stats['top'][-4:]),passed=stats['passed'],reported_replaced=totals,
            prompt_down_reuse_projection=union)
    if len(scopes)!=4:raise ValueError('unmatched process scopes')
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('primary')
    p.add_argument('pins',nargs=2);a=p.parse_args()
    print(json.dumps(audit(a.root,a.primary,a.pins),sort_keys=True,allow_nan=False))
