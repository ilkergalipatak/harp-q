"""Storage-only replay of actual missed V4 leaves *and* unfunded mandatory parents."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from audit_ffn_floor import read
from audit_w2_first import BANK
from budget_scope import cgroup
from harpq.channel_bands import LEAF
from harpq.conditional_up import VBANK
from harpq.integrity import sha256_file
from harpq.v4_residual_cache import capacity,extent_runs,replay
from harpq.w4_activation import CATALOG
from read_mistral_parent_sweep import measure

SCHEDULE='69c2fe460571468dfd0dd78b263aa8de17714494ca7fe6e4deef3ffcce65b04d'


def parents(a,bank):
    old=read(a.gates/'manifest.json',BANK)['matrices']
    fit=read(a.fit/'manifest.json',CATALOG)['matrices'];result=[]
    for i in range(32):
        tag=f'model.layers.{i}.mlp.'
        n=tag+'gate_proj'
        if i<a.donors or a.gib==2 and i>=11:
            m=old[n];v=fit[n]
            if v['sha']['g0']!=m['sha']['g0'] or v['size']!=m['sizes']['t1']:raise ValueError('gate ancestry')
            for key,path,pin in [('g0',a.gates,m['sha']['g0']),('t1',a.fit/'diag',v['sha']['diag'])]:
                result.append((n,key,m['sizes'][key],path/(n+'.'+key),pin))
        for role in ('up','down'):
            if a.gib==2 and (i,role)!=(0,'up'):
                n=tag+role+'_proj';v=bank[str(i)]
                result.append((n,'g0',v[role+'_bytes'],a.bank/(n+'.g0'),v[role]))
    if sum(v[2] for v in result)!=(1752498176 if a.gib==2 else 0)+capacity(a.donors)['disk']:
        raise ValueError('unfunded parent bill')
    return result


def requests(plan,gib,donors,mode):
    if sha256_file(plan)!=SCHEDULE:raise ValueError('wrong immutable schedule')
    with np.load(plan,allow_pickle=False) as f:
        row=f['row'][:22];hot=f[f'hot{donors}']
    return list(replay(row,donors,mode,hot,with_misses=True))[15:]


def run(a):
    cg=cgroup(a.gib);layers=read(a.bank/'catalog.json',VBANK,2<<20)['layers']
    files=parents(a,layers);mandatory=len(files);index={};plans=[]
    for r in requests(a.plan,a.gib,a.donors,a.mode):
        row=list(range(mandatory))
        for i,miss in enumerate(r['misses']):
            name=f'L{i:02d}';p=a.bank/(name+'.joint');pages=layers[str(i)]['pages']
            for j,h in extent_runs(miss,i):
                k=(i,j,h)
                if k not in index:
                    pins=pages[j//4][2+j%4:2+j%4+h]
                    if h==1:
                        digest=pins[0]
                    else:
                        with p.open('rb') as f:
                            f.seek(j*LEAF);raw=f.read(h*LEAF)
                        if len(raw)!=h*LEAF or [sha256(raw[z:z+LEAF]).hexdigest() for z in range(0,len(raw),LEAF)]!=pins:
                            raise ValueError('wrong adjacent paid frames')
                        digest=sha256(raw).hexdigest()
                    index[k]=len(files)
                    files.append((name,j,h*LEAF,p,digest,j*LEAF,448*LEAF))
                row.append(index[k])
        if sum(files[v][2] for v in row[mandatory:])!=r['optional']:raise ValueError('miss reconstruction')
        plans.append(row)
    a.lanes=8;measure(a,cg,files,plans)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('bank','gates','fit','plan','out'):p.add_argument(k,type=Path)
    p.add_argument('gib',type=int,choices=(2,4));p.add_argument('donors',type=int,choices=(0,2,8))
    p.add_argument('mode',choices=('fixed','last'));run(p.parse_args())
