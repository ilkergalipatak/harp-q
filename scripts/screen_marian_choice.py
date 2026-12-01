"""No model forward: exact local errors on the frozen ordinary-dynamic activation tape."""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
from audit_marian_bands import SEAL
from budget_scope import cgroup,save
from fit_marian_local_parent import stripes
from harpq.down_fallback import fields,reconstruct
from harpq.lazy_experts import bound_bytes
from harpq.marian_audit import local_projection
from harpq.marian_choice import choices,reduce
from harpq.marian_local_parent import unwire
from marian_encoder_stage import checksum

TRACE='4bce78a3e5819ced8a07ddd92a49f52e58d9e983572b509fc809440869db0115'
TABLE='f7215efafb1bdfbce9bf262fd4824c277c1a74bb562148ac9dbdb0dd32020cec'
CAL='775c134486fbefe3afadb47412984fdb7f83ee614613eccb774c0f8b56d6bd1c'


def capture(a):
    cg=cgroup(1)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU diagnostic only')
    root=a.root;crc=checksum(a.crc);layers=[]
    seal=json.loads(bound_bytes(root/'core/seal.json',SEAL,1<<20))
    fixed=json.loads(bound_bytes(root/'cal-run/result.json',CAL,1<<20))['fixed']
    d=root/'dynamic-projection';r=json.loads(bound_bytes(d/'result.json',TRACE,1<<20))
    tabs=unwire(bound_bytes(a.table,TABLE,4096));err=[]
    with np.load(BytesIO(bound_bytes(d/'projections.npz',r['projections'],16<<20)),allow_pickle=False) as z:
        xx,yy,bias=(z[k] for k in ('x','y','bias'))
    if (xx.shape,yy.shape,bias.shape)!=((6,101,2048),(6,101,512),(6,512)):raise ValueError('trace geometry')
    for i,x in enumerate(xx):
        def weight(tag):
            name=f'{tag}-{i}.npy'
            return np.load(BytesIO(bound_bytes(root/'oracle'/name,seal['oracle'][name],5<<20)),allow_pickle=False)
        original,old,high=[weight(k) for k in ('original','w4','w6')]
        base=np.concatenate([reconstruct(*fields(p,512),tabs[i]) for p in stripes(root/'pack',seal,i,2,crc)])
        energy,cost=choices(x,base,high.T,original.T,8);picked=energy.argmax(1).tolist()
        if picked!=[v[1] for v in r['rows'][i]]:raise ValueError('archived energy choices differ')
        old_y=local_projection(x,old,high,picked,bias[i])
        if not np.allclose(old_y,yy[i],rtol=2e-5,atol=2e-4):raise ValueError('activation replay mismatch')
        err.append(float(np.abs(old_y-yy[i]).max()))
        ref=original.T[::2].astype('f8')
        fit=[np.square(ref-w[::2]).reshape(8,-1).sum(1) for w in (base,high.T)]
        layers.append(dict(energy=energy.tolist(),cost=cost.tolist(),fit=np.stack(fit,axis=1).tolist(),fixed=fixed[i]))
    reduce(layers,r['ends'])
    save(a.out,dict(layers=layers,ends=r['ends'],trace=TRACE,table=TABLE,max_error=err,
            peak=int((cg/'memory.peak').read_text()),events=dict(s.split() for s in (cg/'memory.events').read_text().splitlines())))


def replay(path,pin):
    r=json.loads(bound_bytes(path,pin,1<<20))
    if ((r['trace'],r['table'])!=(TRACE,TABLE) or len(r['max_error'])!=6 or
            not 0<r['peak']<=1<<30 or any(r['events'][k]!='0' for k in ('oom','oom_kill'))):
        raise ValueError('wrong capture')
    return dict(**reduce(r['layers'],r['ends']),raw=pin)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='mode',required=True)
    w=subs.add_parser('capture')
    for k in ('root','table','crc','out'):w.add_argument(k,type=Path)
    z=subs.add_parser('replay');z.add_argument('raw',type=Path);z.add_argument('pin')
    a=p.parse_args()
    if a.mode=='capture':capture(a)
    else:print(json.dumps(replay(a.raw,a.pin),sort_keys=True,allow_nan=False))
