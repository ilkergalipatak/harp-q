"""Audit both full published Mixtral-Instruct decode splits on CPU and RTX. No model weights."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from budget_scope import save
from harpq.censored_routes import PAIRS
from harpq.checkpoint_block import expect_sessions
from harpq.decode_routes import active_decode, opening_counts
from harpq.integrity import sha256_file

SOURCES={
 'xsum':('ae3352654578e625d6140b4767b69872a39dab1a',11334,[
 '2349a6081648aae79c5e78e69d4c4ad88353d016c1301097c37f4a0f5b604a95',
 'ad4e5cebfdc5436923ba01659f138d60f235abec5991bf0bc996c5b61dd487be',
 '0f425cf5609d6ee1fcc0b64376ce5bd2cc6933ffec3e978a666b25f52e62a1e7',
 '4ae8632c3ed60fe3b04df27adc3842e1f9c2f75357dfe501ab69c47eba96a9d0']),
 'wmt16':('0eb8b39bdcd38f52cd5ea9944745f6a4df358963',10000,[
 'c0a1ce05857f21f85219efcca770f8cc1fa0afd792668e4ed94bfb6ceb31001c'])}


def check(ok,message):
    if not ok:raise ValueError(message)


def gpu_tables():
    import torch
    lookup=np.full((8,8),-1)
    pairs=PAIRS.tolist()
    costs=np.empty((2,28,28),dtype='i1')
    for i,p in enumerate(pairs):
        lookup[p[0],p[1]]=lookup[p[1],p[0]]=i
        for j,q in enumerate(pairs):
            for g in (0,1):
                # Start with two previous sessions in actual HF expert execution order.
                end,opened=expect_sessions(p,[q],bool(g));check(end==q,'invalid final seats')
                costs[g,i,j]=len(opened)
    return torch.tensor(lookup,device='cuda'),torch.tensor(costs,device='cuda')


def verify_gpu(routes,arms,tables):
    import torch
    lookup,cost=tables;q=torch.as_tensor(routes,device='cuda')
    ix=lookup[q[...,0],q[...,1]]
    for g,counts in enumerate(arms):
        out=torch.full(ix.shape,2,device='cuda',dtype=torch.int8)
        out[:,:,1:]=cost[g,ix[:,:,:-1],ix[:,:,1:]]
        check(np.array_equal(out.cpu().numpy(),counts),'per-position CPU/GPU disagreement')


def empty():
    return dict(tokens=0,transitions=0,any_layer=0,affected_requests=0,nonempty=0,
                layer_opens=np.zeros((2,32),dtype='i8'),hist=np.zeros(33,dtype='i8'))


def collect(s,arms,active):
    normal,guard=arms;diff=normal-guard
    counts=diff.sum(axis=1);left=active[:,1:]
    s['tokens']+=int(active.sum());s['transitions']+=int(left.sum())
    s['nonempty']+=int(active.any(1).sum())
    s['affected_requests']+=int(((counts>0)&active).any(1).sum())
    s['any_layer']+=int(((counts[:,1:]>0)&left).sum())
    s['hist']+=np.bincount(counts[:,1:][left],minlength=33)
    for i,a in enumerate(arms):s['layer_opens'][i]+=(a*active[:,None,:]).sum((0,2))


def export(s):
    ls=s['layer_opens'];normal,guard=map(int,ls.sum(1));saved=normal-guard
    check(int(s['hist'].sum())==s['transitions'] and int(s['hist']@np.arange(33))==saved
          and s['any_layer']==s['transitions']-s['hist'][0],'inconsistent counts')
    return dict(**{k:v for k,v in s.items() if k not in ('layer_opens','hist')},
                layer_transitions=32*s['transitions'],normal=normal,guard=guard,saved=saved,
                by_layer=ls.tolist(),saved_histogram=s['hist'].tolist())


def analyze(root,out):
    import pyarrow.parquet as pq
    import torch
    device=torch.cuda.get_device_name();check(device=='NVIDIA GeForce RTX 4090','wrong device')
    tables=gpu_tables();results={}
    for name,(revision,nrows,hashes) in SOURCES.items():
        primary,fixed=empty(),empty();n=0;first=None;trace=sha256();eos_rows=0
        for i,h in enumerate(hashes):
            path=root/f'{name}-{i}.parquet';check(sha256_file(path)==h,'wrong source shard')
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64,columns=['decode_ids','decode_pattern']):
                ids=np.asarray(batch.column(0).to_pylist());q=np.asarray(batch.column(1).to_pylist())
                check(ids.shape==(len(ids),16) and q.shape==(len(ids),32,16,2),'unexpected trace shape')
                active=active_decode(ids);arms=opening_counts(q);verify_gpu(q,arms,tables)
                if first is None:first=q[0,0,active[0]].tolist()
                for row,pair in zip(ids,q,strict=True):
                    trace.update(row.astype('<u2').tobytes());trace.update(pair.astype('u1').tobytes())
                collect(primary,arms,active);collect(fixed,arms,np.ones_like(active))
                n+=len(ids);eos_rows+=int((ids==2).any(1).sum())
        check(n==nrows and first is not None,'split incomplete')
        results[name]=dict(revision=revision,shards=hashes,rows=n,eos_rows=eos_rows,
            first_layer_zero=first,trace_sha=trace.hexdigest(),primary=export(primary),fixed=export(fixed))
        print(name,n,results[name]['primary']['saved'],flush=True)
    save(out,dict(model='Mixtral-8x7B-Instruct-v0.1 (published routes)',torch=torch.__version__,
                  device=device,sources=results))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();analyze(a.root,a.out)
