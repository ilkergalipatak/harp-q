"""Fit on one public decode archive; independently execute the frozen plan on the other."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from budget_scope import save
from harpq.decode_routes import active_decode
from harpq.expert_residency import features,fit,hits,seats
from harpq.integrity import sha256_file
from mixtral_decode_trace import SOURCES,check

BUDGETS=(16,32)
MODES=('static','recent','mixed')
TRACE='a759ad89a218571c857d8cd3eb0c22c351110f51c4675dcdadfc2e52f003d1cd'


def batches(root,name):
    import pyarrow.parquet as pq
    n=0
    for i,h in enumerate(SOURCES[name][2]):
        f=root/f'{name}-{i}.parquet';check(sha256_file(f)==h,'unexpected data shard')
        for batch in pq.ParquetFile(f).iter_batches(batch_size=96,columns=['decode_ids','decode_pattern']):
            ids,q=(np.asarray(batch.column(k).to_pylist()) for k in range(2));n+=len(ids)
            check(ids.shape==(len(ids),16) and q.shape==(len(ids),32,16,2),'unexpected dimensions')
            yield ids,q
    check(n==SOURCES[name][1],'missing requests')


def train(a):
    s=np.zeros((32,8),dtype='i8');r=np.zeros(32,dtype='i8')
    for ids,q in batches(a.root,a.task):
        pin,previous=features(q,ids);s+=pin.sum(0);r+=previous.sum(0)
    plans={b:{mode:fit(s,r,b,mode) for mode in MODES} for b in BUDGETS}
    for b,group in plans.items():
        values={m:int(hits(s[None],r[None],p).sum()) for m,p in group.items()}
        check(all(sum(map(seats,p))==b for p in group.values()) and values['mixed']==max(values.values()),
              'invalid fit')
    save(a.out,dict(task=a.task,revision=SOURCES[a.task][0],plans=plans,shards=SOURCES[a.task][2]))


def cuda_hits(q,active,plans):
    import torch
    # Distinct GPU cache state for each trial, each request and each layer. Nothing preloaded.
    p=torch.tensor(plans,device='cuda')[:,None,:]
    gpu=torch.as_tensor(q,device='cuda');valid=torch.as_tensor(active,device='cuda')
    shape=(len(plans),len(q),32)
    live=torch.zeros(shape,device='cuda',dtype=torch.int64);counts=torch.zeros_like(live)
    for j in range(q.shape[2]):
        left=1<<gpu[:,:,j,0];right=1<<gpu[:,:,j,1];now=left|right
        keep=valid[:,j,None]
        counts+=keep*(((live&left)!=0).long()+((live&right)!=0).long())
        live=torch.where(keep,torch.where(p==-1,now,live|(p&now)),live)
    return counts.cpu().numpy()


def interval(a,b):
    # Resample whole paired requests, not correlated layer/token positions.
    rng=np.random.default_rng(232639)
    draws=[]
    for _ in range(1000):
        i=rng.integers(0,len(a),size=len(a));base=int(a[i].sum());check(base>0,'empty bootstrap')
        draws.append(100*(base-int(b[i].sum()))/base)
    return np.quantile(draws,[.025,.975]).tolist()


def score(a):
    import torch
    check(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong GPU')
    check(sha256_file(a.plan)==a.digest,'fit receipt changed')
    doc=json.loads(a.plan.read_bytes());src=doc['task']
    check(src in SOURCES and src!=a.task and doc['revision']==SOURCES[src][0]
          and doc['shards']==SOURCES[src][2],'wrong direction or source')
    keys=[(b,m) for b in BUDGETS for m in MODES];plans=[doc['plans'][str(b)][m] for b,m in keys]
    for (b,m),p in zip(keys,plans,strict=True):
        check(len(p)==32 and sum(map(seats,p))==b and (m!='static' or -1 not in p)
              and (m!='recent' or set(p)<=set((-1,0))),'plan violates budget or arm')
    costs=[];total=rows=0;twoseat=np.zeros(32,dtype='i8')
    for ids,q in batches(a.root,a.task):
        pin,previous=features(q,ids);active=active_decode(ids);maximum=active.sum(1)*64
        got=cuda_hits(q,active,plans)
        want=np.stack([hits(pin,previous,p) for p in plans])
        check(np.array_equal(got,want),'per-request/layer hit mismatch')
        costs.append(maximum-want.sum(2));total+=int(maximum.sum());rows+=len(ids)
        twoseat+=previous.sum(0)
    check(sha256_file(a.trace)==TRACE,'unrecognized earlier decode experiment')
    prior=json.loads(a.trace.read_bytes())['sources'][a.task]['primary']
    check(rows==SOURCES[a.task][1] and total==64*prior['tokens'] and
          (total//32-twoseat).tolist()==prior['by_layer'][1],'different decode population')
    costs=np.concatenate(costs,axis=1);results={}
    for b in BUDGETS:
        arms={m:costs[keys.index((b,m))] for m in MODES}
        sums={m:int(v.sum()) for m,v in arms.items()}
        best=min(('static','recent'),key=lambda m:sums[m])
        cells={m:dict(delta_pct=100*(sums[m]-sums['mixed'])/sums[m],paired_interval=interval(v,arms['mixed']))
               for m,v in arms.items() if m!='mixed'}
        results[b]=dict(misses=sums,baselines=cells,stronger=best,passed=100*sums['mixed']<=99*sums[best],
                        dynamic_layers=plans[keys.index((b,'mixed'))].count(-1))
    save(a.out,dict(train=src,test=a.task,train_sha=a.digest,gpu=torch.cuda.get_device_name(),
         torch=torch.__version__,trace=TRACE,requests=rows,expert_calls=total,results=results,
         paired_misses_sha=sha256(costs.astype('<i8').tobytes()).hexdigest()))
    print(src,'->',a.task,results,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('fit','score'))
    p.add_argument('task',choices=tuple(SOURCES));p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--plan',type=Path);p.add_argument('--digest');p.add_argument('--trace',type=Path)
    a=p.parse_args()
    if a.mode=='score' and not all((a.plan,a.digest,a.trace)):p.error('score needs --plan, --digest and --trace')
    (train if a.mode=='fit' else score)(a)
