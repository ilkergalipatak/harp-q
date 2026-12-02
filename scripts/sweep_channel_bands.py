"""Construct the exact warm token working set from capacity and the sealed live route."""
import argparse
from pathlib import Path
from audit_rank_budget import MANIFEST,read
from audit_w2_first import BANK
from budget_scope import cgroup
from harpq.anchor_residency import sizes
from harpq.b1_reader import cost,placement
from harpq.channel_bands import JOINT,LEAF
from harpq.integrity import sha256_file
from harpq.qsmall import admission_limits
from harpq.w4_activation import CATALOG
from read_mistral_parent_sweep import measure

PHYSICAL='8144a07440417a5f0cf47491049e737c898c08c4fc5fd38d8d63eae4ba2f4516'


def specs(a,verify_files=False):
    ix=read(a.pack/'manifest.json',MANIFEST)['matrices'];b=read(a.bank/'manifest.json',BANK)['matrices']
    v=read(a.fit/'manifest.json',CATALOG)['matrices'];physical=read(a.physical,PHYSICAL)
    costs={n:cost(b[n],'t',2 if n.endswith('gate_proj') else 1) if n in b else sizes(m,4) for n,m in ix.items()}
    gp,hp,_=admission_limits(a.gib);slots=placement(costs,gp-(8<<20)-49152,hp-(8<<20));result=[]
    for n in sorted(set(ix)-set(slots)):
        if n in b:
            z=b[n];result.append((n,'g0',z['sizes']['g0'],a.bank/(n+'.g0'),z['sha']['g0']))
            if n.endswith('gate_proj'):result.append((n,'diag',v[n]['size'],a.fit/'diag'/(n+'.t1'),v[n]['sha']['diag']))
        else:
            for i,(s,h) in enumerate(zip(ix[n]['size'],ix[n]['sha'],strict=True)):
                result.append((n,str(i),s,a.pack/(n+'.'+str(i)),h))
    joint=read(a.joint/'catalog.json',JOINT,2<<20)['layers'] if getattr(a,'joint',None) else {}
    for i in range(32):
        log=physical['layers'][str(i)];n=f'model.layers.{i}.mlp.up_proj';p=a.fit/'diag'/(n+'.t1')
        if joint:
            for k in log['ids']:
                pin,*leaves=joint[str(i)][k]
                if leaves!=[z[-1] for z in log['child_calls'] if z[1]==k]:raise ValueError('bundle changes requested frames')
                result.append((f'L{i:02d}',f'joint:{k}',4*LEAF,a.joint/f'L{i:02d}.joint',pin,k*4*LEAF,112*4*LEAF))
            continue
        if verify_files and sha256_file(p)!=v[n]['sha']['diag']:raise ValueError('wrong complete up file')
        for role,k,d,off,sz,pin in log['child_calls']:
            n=f'model.layers.{i}.mlp.{role}_proj';tag=f't{d}'
            p=(a.fit/'diag' if role=='up' else a.bands)/(n+'.'+tag)
            if off!=k*sz or sz!=143360:raise ValueError('wrong band offset or size')
            result.append((n,f'{tag}:{k}',sz,p,pin,off,112*sz))
    if sum(s[2] for s in result)!={2:2213543936,4:413138944}[a.gib]:raise ValueError('unexpected total framed bill')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('pack','bank','fit','bands','physical','out'):p.add_argument(n,type=Path)
    p.add_argument('gib',type=int,choices=(2,4));p.add_argument('--joint',type=Path)
    a=p.parse_args();a.lanes=8;measure(a,cgroup(a.gib),specs(a,True))
