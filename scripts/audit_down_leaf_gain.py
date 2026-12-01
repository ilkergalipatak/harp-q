"""Portable source-pinned check of paired SSE, language loss, and admission."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_micro_wire import GPU,MANIFEST
from harpq.down_generation import PACK
from harpq.down_leaf_gain import local_rows,verdict
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from harpq.mlp_leaf_trade import request
from harpq.qswap import MAP,PINS

TABLE='19d01211908e3f86e796d079fc01172c4ea105054a85f5e2102f678bee7c42a6'
HEADER='2d1ba10df9a863bfce9e87bcd7c3c039889cd44449c49f507f9f24aae9bdb90d'


def audit(root,pins):
    z=[json.loads(bound_bytes(root/k/'result.json',p,1<<20)) for k,p in zip(('energy','gain'),pins,strict=True)]
    e,g=z
    for k,v in zip(('energy','gain'),z,strict=True):
        verify_admission(GPU,v['idle'])
        if ((v['policy'],v['arm'],v['panel'],v['original'],v['mc1'],v['map'],v['gpu'])!=
            (k,'center',PINS['fit'],MANIFEST,PACK,MAP,GPU) or
            (v['calls'],v['model_stage_bytes'],v['coeff_bytes'],v['coeff_sha'],v['manifest'])!=
            (224,5880938496,1835008,TABLE,HEADER) or v['diagnostic_bf16_bytes']!=3758096384*(k=='energy')
            or not 0<v['peak']<=4<<30 or any(v['events'][q]!='0' for q in ('oom','oom_kill')) or
            set(v['routes'])!={f'{i}-{r}' for i in range(32) for r in ('up','down')}):
            raise ValueError('wrong fit, precision, stage budget or incomplete forward')
        for i in range(32):
            u,d=[v['routes'][f'{i}-{r}'] for r in ('up','down')]
            request('center',u['last'],d['last'])
            rec=[(u,59),(d,112)]
            if k=='energy':
                s=v['turnover'][str(i)]['shadow'];request('center',u['last'],s['last']);rec.append((s,112))
            if any(a['shape']!=[32,64,size] or len(bytes.fromhex(a['sha']))!=32 for a,size in rec):
                raise ValueError('wrong route geometry')
    if (e['scope']==g['scope'] or e['boot']!=g['boot'] or g['turnover'] or g['matched_sse'] or
        e['routes']['0-up']!=g['routes']['0-up'] or e['turnover']['0']['shadow']!=g['routes']['0-down']):
        raise ValueError('mismatched first intervention or measurement trajectory')
    a,b,t=local_rows(e['matched_sse'],e['turnover'])
    l,r=[np.asarray(v['target_losses']) for v in z]
    gate=verdict(l,r,a,b)
    # Reconstruct all interval endpoints independently using whole-window multiplicities.
    rng=np.random.Generator(np.random.PCG64(620480))
    counts=np.stack([np.bincount(v,minlength=32) for v in rng.integers(32,size=(10000,32))])
    for j,(phase,s) in enumerate([('first16',slice(16)),('suffix',slice(16,None))]):
        span=r[:,s].mean(1)-l[:,s].mean(1);ratio=(counts@b[:,j])/(counts@a[:,j])
        expected=[100*np.expm1(span.mean()),100*np.expm1(np.quantile(counts@span/32,.95)),
                  b[:,j].sum()/a[:,j].sum(),np.quantile(ratio,.95)]
        if not np.allclose(expected,[*gate[phase]['ppl_pct'],*gate[phase]['sse_ratio']],atol=2e-11,rtol=0):
            raise ValueError('independent paired interval mismatch')
    return dict(raw=list(pins),panel=PINS['fit'],**gate,mechanism=t,coeff_bytes=1835008,
                suffix_ppl=[float(np.exp(v[:,16:].mean())) for v in (l,r)])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('pins',nargs=2)
    a=p.parse_args();print(json.dumps(audit(a.root,a.pins),sort_keys=True,allow_nan=False))
