"""Attribute the already disclosed calibration result; never select a hybrid."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_down_leaf_gain import GPU,HEADER,TABLE,audit
from harpq.down_leaf_gain import attribution
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from harpq.mlp_leaf_trade import request

NATURAL=('7841a948d0d2c4843ec50c8c77944184e3ee1f7bd6e72ec9a12ca68519894552',
         '2a452584765d6bb0807cb57827b028587888485281b2bd645193275b670e1cb7')


def check(root,pins):
    base=root/'runs';score=audit(base,NATURAL)
    if score['advance']:raise ValueError('requires the previous failed joint result')
    def load(path,pin):return json.loads(bound_bytes(path/'result.json',pin,1<<20))
    ee,gg=[load(base/k,p) for k,p in zip(('energy','gain'),NATURAL,strict=True)]
    crossed=[]
    for mode,donor,p in zip(('energy-last-gain','gain-last-energy'),(ee,gg),pins,strict=True):
        v=load(root/'cross'/mode,p);verify_admission(GPU,v['idle'])
        if (v['policy']!=mode or v['turnover'] or v['matched_sse'] or v['diagnostic_bf16_bytes'] or
            not 0<v['peak']<=4<<30 or any(v['events'][k]!='0' for k in ('oom','oom_kill')) or
            any(v[k]!=donor[k] for k in ('arm','gpu','map','original','mc1','panel','boot','calls',
                                          'manifest','coeff_sha','coeff_bytes','model_stage_bytes'))):
            raise ValueError('unmatched cross')
        if (set(v['routes'])!=set(donor['routes']) or any(v['routes'][k]!=row for k,row in donor['routes'].items()
                if k!='31-down') or v['manifest']!=HEADER or v['coeff_sha']!=TABLE):
            raise ValueError('a supposedly fixed computation changed its band order')
        r=v['routes']['31-down']
        request('center',v['routes']['31-up']['last'],r['last'])
        if r['shape']!=[32,64,112] or len(bytes.fromhex(r['sha']))!=32:raise ValueError('last quota')
        if mode=='energy-last-gain' and r!=ee['turnover']['31']['shadow']:
            raise ValueError('counterfactual terminal route did not reproduce')
        crossed.append(v)
    eg,ge=crossed;cells=(ee,ge,eg,gg)
    if len({v['scope'] for v in cells})!=4:raise ValueError('need four separate processes')
    loss=[np.asarray(v['target_losses']) for v in cells]
    result=attribution(*loss)
    # Different arithmetic: paired effects in each bootstrap sample, computed from cell means.
    ix=np.random.Generator(np.random.PCG64(620481)).integers(0,32,(10000,32))
    counts=np.stack([np.bincount(row,minlength=32) for row in ix])
    for ph,s in [('first16',slice(16)),('suffix',slice(16,None))]:
        a,b,c,d=[1000*np.r_[v[:,s].mean(),counts@v[:,s].mean(1)/32] for v in loss]
        exp=dict(early_mnat=(b-a+d-c)/2,last_mnat=(c-a+d-b)/2,
                 difference_mnat=b-c,interaction_mnat=d-b-c+a,total_mnat=d-a)
        for k,z in exp.items():
            if not np.allclose(result[ph][k],np.r_[z[0],np.quantile(z[1:],[.025,.975])],rtol=0,atol=1e-10):
                raise ValueError('paired bootstrap failed to replay')
    return dict(primary=list(NATURAL),crossed=list(pins),primary_advance=False,
                reproduced_donor_route_records=[63,63],**result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('pins',nargs=2)
    a=p.parse_args();print(json.dumps(check(a.root,a.pins),sort_keys=True,allow_nan=False))
