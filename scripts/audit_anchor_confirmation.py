"""Portable new-panel verdict; check actual depth tables and double-scored losses before inference claims."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from harpq.anchor_confirmation import SEAL,GATE,CHOICE,EXECUTABLE,final_decision
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from audit_anchor_allocation import compare,GGUF,ARCHIVE,MANIFEST,SEAL as OLD
from audit_anchor_blocks import GPU,SEAL as TRAIN
from audit_anchor_gguf_raw import verify


def check_table(m,table,donor,receiver):
    if len(table)!=len(m) or len(m)!=224:raise ValueError('bad plan length')
    file=payload=0
    for n,d in zip(sorted(m),table,strict=True):
        layer=int(n.split('.')[2])
        if d!=(2 if layer==donor else 4 if layer==receiver else 3):raise ValueError('wrong sealed placement')
        file+=sum(m[n]['size'][:d]);r,c=m[n]['shape'];payload+=r*c//64+r*c*d//4
    return [file,payload]


def audit(a):
    def read(p):return json.loads(p.read_bytes())
    def bound(p,h):return json.loads(bound_bytes(p,h,1<<20))
    def require(v,msg):
        if not v:raise ValueError(msg)
    f=a.root;training=bound(a.training,GATE);m=bound(a.manifest,MANIFEST)['matrices']
    seal=bound(f/'panels/seal.json',SEAL);old=bound(a.old/'seal.json',OLD)
    require(training['gate']['pass'] and training['choice']==CHOICE,'training gate')
    seen=set()
    for root,meta,field in [(a.old,old,'file'),(a.recent,bound(a.recent/'seal.json',TRAIN)['panels'],'ids'),
                            (f/'panels',seal,'file')]:
        for k,v in meta.items():
            p=root/(k+'.npy');require(sha256_file(p)==v[field],'wrong token IDs')
            ids=np.load(p,allow_pickle=False)
            require(ids.shape==({'cal':16,'fit':32}.get(k,64),65) and ids.dtype==np.int64,'token shape')
            for row in ids:
                g={row[i:i+12].tobytes() for i in range(54)}
                require(not (seen & g),'overlapping text');seen.update(g)
    d,u=training['donor'],training['receiver']
    pairs=dict(w6=(None,None),chosen=(d,u),rotated=((d+13)%32,(u+13)%32))
    proofs={};bill=training['per_gate_forward']
    for k,v in pairs.items():
        p=f/'score'/(k+'.bin');require(check_table(m,p.read_bytes(),*v)==bill,'unmatched file/H2D bill')
        proofs[k]=sha256_file(p)
    raw=read(f/'raw-proof.json');panels={};gpu_err=0
    previous=bound(a.archive,ARCHIVE)['arms']['q4_k_m']['windows']
    for k in ('replay','wiki','play'):
        p=f/'external'/(k+'.json');r=read(p)
        require(r['executable']==EXECUTABLE and r['gguf']==GGUF and r['gpu']==GPU and
                raw[k]['source']==sha256_file(p) and raw[k]['targets']==4096 and raw[k]['max_window_delta']<1e-11,'GGUF evidence')
        if k=='replay':
            replay=float(abs(np.array(r['windows'])-previous).max())
            require(replay==r['max_old_delta']<=.002,'old GGUF score mismatch');continue
        v=seal[k];h=v['file'];require(v['choice']==CHOICE and v['gate']==GATE and r['panel']==h,'wrong panel')
        starts=list(old[k]['starts'])
        for s in v['starts']:
            require(all(abs(s-t)>=129 for t in starts),'old or adjacent coordinates')
            starts.append(s)
        x={'q4':r['windows']}
        for arm,digest in proofs.items():
            z=read(f/'score'/f'{k}-{arm}.json');x[arm]=z['windows']
            err=float(abs(np.array(x[arm])-z['independent']).max())
            require(z['arm']==arm and z['ids']==h and z['choice']==CHOICE and z['table']==digest and
                    z['seal']==SEAL and z['manifest']==MANIFEST and z['gpu']==GPU and z['calls']==224 and
                    [z['file'],z['h2d']]==bill and err==z['err']<1e-11,'HARP score source')
            gpu_err=max(gpu_err,err)
        panels[k]=x
    report=final_decision(panels)
    for k,v in panels.items():
        alt={arm:compare(v['chosen'],v[arm]) for arm in ('rotated','q4','w6')}
        for arm,z in alt.items():
            require(all(abs(z[fld]-report[k]['comparisons'][arm][fld])<1e-12 for fld in z),'inconsistent bootstrap')
        gate=(alt['q4']['upper']<=math.log1p(.01) and alt['w6']['upper']<0 and
              alt['w6']['mean']<=-.005 and alt['rotated']['upper']<0)
        require(gate==report[k]['passed'],'decision drift')
    return dict(seal=SEAL,training=GATE,choice=CHOICE,gguf=GGUF,tables=proofs,bill=bill,
                max_q4_replay=replay,max_harp_double_score=gpu_err,verdict=report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(required=True,dest='mode')
    for mode,fields in [('raw',['root','old']),('result',['root','training','manifest','archive','old','recent'])]:
        q=sub.add_parser(mode)
        for k in fields:q.add_argument(k,type=Path)
    a=p.parse_args()
    print(json.dumps(verify(a,panel_seal=SEAL) if a.mode=='raw' else audit(a),sort_keys=True,allow_nan=False))
