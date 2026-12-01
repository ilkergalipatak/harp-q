"""Reproduce two sealed first-chunk prefix decisions against authenticated external Q4 target scores."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_micro_teacher import ledger,read,require
from audit_prompt_policy import audit
from audit_qlayer import check_external
from harpq.lazy_experts import bound_bytes
from harpq.physical_cohort import prompt_chunk_result,prompt_pins

Q4={'wiki':'fb4d661eabd18e162deb5dff561b3bd1862d99ededca3c8f71301a6b1d5e49e4',
    'play':'7e6ced53f958521ada864536caed07f05178b1186ed66f995d583e6a6c77e4d7'}
DEV='c092b1879a33351648f63cc66c556bf9d5e78a9910da2f848572fdf81cfc7bd8'


def external(parent,key,*,dest=None):
    pin=prompt_pins(key)[0];d=parent/'external-0'
    ids=np.load(BytesIO(bound_bytes(parent/'panels/chunk-0.npy',pin,65536)),allow_pickle=False)
    ext=read(d/'result.json',Q4[key]);losses=None if dest is None else []
    means=check_external(d,ext,ids,pin,dest is not None,target_rows=losses)
    if dest is not None:
        with dest.open('xb') as f:np.save(f,np.asarray(losses,dtype='<f8'),allow_pickle=False)
    return means


def report(study,root,dev,pin):
    require(read(dev/'verified.json',DEV)['suffix']['advance'] is True)
    pins=ledger(study/'receipts.sha256',pin);sources={};intervals={};boot=None;scopes=set()
    require(set(pins)=={k+'/'+path for k in Q4 for path in ('prompt-choice/result.json','prompt-score/result.json','q4.npy')})
    for k in Q4:
        d=study/k;parent=root if k=='wiki' else root/'second-source-score-v1'
        prefix,score,qpin=(pins[k+'/'+p] for p in ('prompt-choice/result.json','prompt-score/result.json','q4.npy'))
        a,b,choices,dynamic,fixed=audit(d,parent,prefix,score,k)
        boot=a['boot'] if boot is None else boot
        require(boot==a['boot']==b['boot']);scopes.update([a['scope'],b['scope']])
        intervals[k]=[a['interval'],b['interval']]
        means=external(parent,k)
        q=np.load(BytesIO(bound_bytes(d/'q4.npy',qpin,65536)),allow_pickle=False)
        require(q.shape==(64,64) and q.dtype==np.dtype('<f8') and np.isfinite(q).all() and
                (q>=0).all() and np.array_equal(q.mean(1),means))
        sources[k]=dict(prefix=prefix,score=score,q4_receipt=Q4[k],target_sha=qpin,
                        **prompt_chunk_result(choices,dynamic,fixed,q[:,15:]))
    order=[intervals['wiki'][0],*intervals['play'],intervals['wiki'][1]]
    require(len(scopes)==4 and all(x[1]<y[0] for x,y in zip(order,order[1:])))
    return dict(development=DEV,ledger=pin,boot=boot,sources=sources,advance=all(v['advance'] for v in sources.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    ex=sub.add_parser('export');ex.add_argument('parent',type=Path);ex.add_argument('key',choices=tuple(Q4));ex.add_argument('dest',type=Path)
    re=sub.add_parser('report')
    for s in ('study','root','dev'):re.add_argument(s,type=Path)
    re.add_argument('pin');a=p.parse_args()
    if a.cmd=='export':external(a.parent,a.key,dest=a.dest)
    else:print(json.dumps(report(a.study,a.root,a.dev,a.pin),sort_keys=True,allow_nan=False))
