"""Audit the public, censored Mixtral prefill data. Does not load model weights."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from harpq.censored_routes import PAIRS, allowed_pairs, path_bounds
from harpq.checkpoint_block import expect_sessions
from harpq.integrity import sha256_file
from budget_scope import save

REV='133e771294f8d4b4a893e8b844da55a76f3ad2e3'
FILES={'run_meta.json':'03978d13a2e84ed040f865e90668dfd41da41f300f60baeec95321007ea6d35e',
       'prompts_input.parquet':'58cc98ecef2e0926fe3b0606c8efef8630bdc798fa7770d7cf22f2b4ad56aa62',
       'final_routing.parquet':'44097725bab3c0604e841cd5dc0c5f67ac4a6a4e0127cc29a1b5ce5ef9635050',
       'token_events.parquet':'80e5893fc8845f096e6ba359ac1fd390d738cf6086be3b77415032da0b50f257'}


def check(ok,msg):
    if not ok:raise ValueError(msg)


def load_rows(root):
    import pyarrow.parquet as pq
    check(all(sha256_file(root/n)==h for n,h in FILES.items()),'foreign source file')
    meta=json.loads((root/'run_meta.json').read_text());layers=meta['route_all_layers']
    check(meta['repo']=='mistralai/Mixtral-8x7B-v0.1' and meta['complete'] and
          meta['sets']['wiki']==1100 and meta['window']==127 and len(layers)==11,'unexpected capture')
    watched=np.zeros(32,dtype='u1')
    for item in meta['experts_of_interest']:
        l,e=map(int,re.fullmatch(r'L(\d+)E(\d+)',item).groups());watched[l]|=1<<e
    check(np.flatnonzero(watched).tolist()==layers,'watched layer mismatch')
    prompts=pq.read_table(root/'prompts_input.parquet',columns=['idx','window','n_tok','ids'],
                          filters=[('set','=','wiki')]).to_pylist()
    prompts.sort(key=lambda row:row['window'])
    check([r['window'] for r in prompts]==list(range(1100)),'window provenance')
    lookup=np.full(meta['n_prompts'],-1);ids=[]
    for i,r in enumerate(prompts):
        tok=json.loads(r['ids']);p=r['idx'];ids.append(p)
        check(0<=p<len(lookup) and lookup[p]==-1 and r['n_tok']==len(tok)==128 and
              tok[0]==1 and all(type(x) is int and 0<=x<32000 for x in tok),'unexpected prompt')
        lookup[p]=i
    layer_index=np.full(32,-1);layer_index[layers]=np.arange(len(layers))
    def masks(file,idcol,positions):
        cols=[idcol,'layer','expert']+(['pos'] if positions else [])
        tab=pq.read_table(root/file,columns=cols)
        p,l,e=[tab[k].to_numpy().astype('i8') for k in cols[:3]]
        check(((0<=p)&(p<len(lookup))).all(),'invalid source prompt')
        keep=lookup[p]>=0;p,l,e=lookup[p[keep]],l[keep],e[keep]
        pos=tab['pos'].to_numpy()[keep] if positions else np.zeros_like(p)
        n=128 if positions else 1
        check(((0<=l)&(l<32)).all() and ((0<=e)&(e<8)).all() and
              ((0<=pos)&(pos<n)).all() and ((watched[l]&(1<<e))!=0).all(),'invalid event')
        li=layer_index[l];key=(((p*len(layers)+li)*n+pos)*8+e)
        check(len(np.unique(key))==len(key),'duplicate event')
        result=np.zeros((len(ids),len(layers),n),dtype='u1')
        np.bitwise_or.at(result,(p,li,pos),(1<<e).astype('u1'))
        return result
    z=masks('token_events.parquet','prompt',True)
    check(np.array_equal(z[:,:,-1:],masks('final_routing.parquet','idx',False)),'last-position mismatch')
    return z[:,:,1:],layers,watched,ids


def cuda_bounds(seen,watch):
    import torch
    ps=PAIRS.tolist()
    costs=[[len(expect_sessions(p,[q],False)[1])-len(expect_sessions(p,[q],True)[1]) for q in ps] for p in ps]
    cost=torch.tensor(costs,device='cuda',dtype=torch.int16)
    vis=torch.tensor([sum(1<<e for e in pair if (1<<e)&watch) for pair in ps],device='cuda')
    a=torch.tensor(seen,device='cuda')[:,:,None]==vis
    zero=torch.zeros(a[:,0].shape,device='cuda',dtype=torch.int16)
    lo=torch.where(a[:,0],zero,30000);hi=torch.where(a[:,0],zero,-30000)
    for t in range(1,seen.shape[1]):
        lo=torch.where(a[:,t],(lo[:,:,None]+cost).amin(1),30000)
        hi=torch.where(a[:,t],(hi[:,:,None]+cost).amax(1),-30000)
    return lo.amin(1).cpu().numpy(),hi.amax(1).cpu().numpy()


def analyze(root,out):
    import torch
    check(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','RTX 4090 required')
    z,layers,watched,ids=load_rows(root);rows=[];witness={}
    for k,layer in enumerate(layers):
        seen=z[:,k];watch=int(watched[layer]);a=allowed_pairs(seen,watch)
        lo,hi=path_bounds(a);l2,h2=cuda_bounds(seen,watch)
        check(np.array_equal(lo,l2) and np.array_equal(hi,h2),'CPU/CUDA disagreement')
        full=a.sum(-1)==1;both=full[:,1:]&full[:,:-1];ix=a.argmax(-1)
        p,q=PAIRS[ix[:,:-1]],PAIRS[ix[:,1:]]
        opp=p[:,:,0]==q[:,:,1];overlap=(p[:,:,:,None]==q[:,:,None,:]).sum((-1,-2))
        for label,jset in [('opportunity',opp),('control',~opp)]:
            points=np.argwhere(both&jset&(overlap==1))
            if len(points):
                w,j=map(int,points[0]);key=[w,layer,j+2]
                if label not in witness or witness[label]['key']>key:
                    witness[label]=dict(key=key,prompt_id=ids[w],positions=[j+1,j+2],
                                        pairs=[p[w,j].tolist(),q[w,j].tolist()])
        rows.append(dict(layer=layer,watch=watch,minimum=int(lo.sum()),maximum=int(hi.sum()),
             transitions=int(both.size),complete=int(both.sum()),complete_opportunities=int((both&opp).sum()),
             path_sha256=sha256(np.column_stack([lo,hi]).astype('<i2').tobytes()).hexdigest()))
    totals={n:sum(r[n] for r in rows) for n in ('minimum','maximum','transitions','complete','complete_opportunities')}
    save(out,dict(revision=REV,files=FILES,source='BF16 prefill; not autoregressive decode',windows=len(ids),
         matched_paths=len(ids)*len(layers),seen_sha=sha256(z.tobytes()).hexdigest(),totals=totals,layers=rows,
         witnesses=witness,gpu=torch.cuda.get_device_name(),torch=torch.__version__))
    print(totals,witness,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();analyze(a.root,a.out)
