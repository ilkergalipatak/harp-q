"""Batched full-model MLP interventions on two selected failures, not a runtime benchmark."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import subprocess

import numpy as np

from audit_packet_clock import read
from budget_scope import save
from embedding_row_pilot import WEIGHTS, require
from harpq.chunk_container import ChunkedContainerReader
from harpq.integrity import sha256_file
from harpq.repaired_envelope import PACKAGE, DEMAND_TABLE, UPPER_IDS
from mistral_spike import SPIKE, projection_family
from mistral_tail import ENVELOPE, bound, tensor
from packet_clock import check_builds, library

SPIKE_REPORT='82054e35ceee284fc0f175946203c0d6670f71cae5d2a9e5505c213bf8c75dd4'
TAIL_REPORT='8186787dc5214da2e1ddb92a0da1c871a93ada9b4c3f635befc84b3b690bc786'
MLP=('gate_proj','up_proj','down_proj')
ARMS=tuple(range(8))+('original','gate8_up4','gate4_up8')


def lane_prefix(arm,part,p):
    require(arm in ARMS and p in (2,3) and part in (*MLP,'q_proj','k_proj','v_proj','o_proj'),'unknown route')
    if arm=='original':return 0
    if part not in MLP:return p
    if isinstance(arm,int):return p if arm & (1<<MLP.index(part)) else 0
    if p==2 or part=='down_proj':return p
    return 4 if (arm=='gate8_up4')==(part=='gate_proj') else 2


def first_recurrence(windows):
    events=[(i,pos) for i,w in enumerate(windows) for pos,pick,rank,_,_ in w['tail'] if pick==SPIKE and rank>=1000]
    require(len(set(i for i,_ in events))>=2,'recurrence condition not met')
    return min(events)


def inputs(spike,tail,upper):
    from audit_repaired_envelope import UPPER_AUDIT
    prior=read(bound(spike/'summary.json',SPIKE_REPORT))
    stats=read(bound(tail,TAIL_REPORT)); i,j=first_recurrence(stats['windows']['W4_then_W6'])
    protocol=read(bound(upper/'audit.json',UPPER_AUDIT))
    env=read(bound(upper/'envelope.json',ENVELOPE))['quality']
    ids=np.load(bound(upper/'inputs/ids.npy',UPPER_IDS),allow_pickle=False)
    require((i,j)==(1,39) and ids[i,j]==13,'wrong selected corpus history')
    old={}
    for arm,key in [('original','OO'),(0,'QO'),(7,'QQ')]:
        old[arm]=np.load(bound(spike/(key+'.npy'),prior['arms'][key]['scores']),mmap_mode='r',allow_pickle=False)
    r=read(bound(upper/'original0/report.json',protocol['reports']['original0']))
    y=tensor(upper/'original0/logits.npy',r['logits'],32)[i,:j+1]
    mix=read(bound(upper/'history/report.json',env['mixed']))['reports']['4']
    q=tensor(upper/'history/host4.npy',mix['logits'],64)[i,:j+1]
    require(mix['spans']==[[0,8,2],[8,64,3]] and stats['ids']==UPPER_IDS,'different corpus schedule')
    return [('database',prior['history'],prior['stage_spans'],old),
            ('corpus',ids[i,:j+1].tolist(),[[(0,8,2),(8,j+1,3)] for _ in range(32)],{'original':y,7:q})]


def exchange_cost():
    # Compare physical geometry, including alignment, not just number of parameters.
    with ChunkedContainerReader(WEIGHTS/'weights',trusted_demand_sha256=DEMAND_TABLE) as reader:
        sizes=defaultdict(list)
        for r in reader.records:
            sizes[r.metadata['matrix_id'],r.stage].append(r.length)
        values=set()
        for layer in range(32):
            four=[sorted(sizes[f'model.layers.{layer}.mlp.{part}',stage])
                  for part in MLP[:2] for stage in (2,3)]
            require(four[0] and all(x==four[0] for x in four),'unequal stage footprints')
            values.add((len(four[0]),sum(four[0]),sum((n+4095)//4096*4096 for n in four[0])))
    require(len(values)==1,'unexpected per-layer geometry')
    n,l,a=values.pop()
    return dict(packets=n,logical=l,aligned=a)


def run(args):
    import torch
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build
    from run_mistral_quality import OriginalWeights
    require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
            text=True).strip() and torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','busy or wrong GPU')
    check_builds(args.matched);bound(WEIGHTS/'receipt.json',PACKAGE)
    cases=inputs(args.spike,args.tail,args.upper);cost=exchange_cost()
    args.out.mkdir(mode=0o700);device_settings()
    result={}
    with ExitStack() as stack, torch.inference_mode():
        raw=OriginalWeights(args.pilot/'assets',stack)
        net,state,order=build(WEIGHTS,True,None,library(args.matched,'generic'))
        packed=state.one_matrix.source

        class Branches(torch.nn.Module):
            def __init__(self,name):
                super().__init__();projection_family(name)
                self.name=name;self.layer=int(name.split('.')[2]);self.part=name.split('.')[-1]

            def forward(self,x):
                state.names.append(self.name)
                require(x.shape[:2]==(len(ARMS),len(ids)),'mixed or missing histories')
                pieces=[]
                for lo,hi,p in schedule[self.layer]:
                    bucket=defaultdict(list)
                    for row,arm in enumerate(ARMS):
                        bucket[lane_prefix(arm,self.part,p)].append(row)
                    chunks=[None]*len(ARMS)
                    for prefix,rows in bucket.items():
                        state.one_matrix.source=raw if prefix==0 else packed
                        z=state.one_matrix.linear(self.name,x[rows,lo:hi],prefix)
                        for b,t in zip(rows,z.unbind(0),strict=True):chunks[b]=t
                    pieces.append(torch.stack(chunks))
                return torch.cat(pieces,dim=1)

        for name in order:
            parent,key=name.rsplit('.',1);setattr(net.get_submodule(parent),key,Branches(name))
        for case,ids,schedule,refs in cases:
            require(len(ids)==40 and len(schedule)==32 and len(order)==len(set(order))==224
                    and refs[7][-1].argmax()==SPIKE and refs['original'][-1].argmax()==13,'wrong frozen contrast')
            state.names.clear();x=torch.tensor([ids]*len(ARMS),device='cuda')
            y=net(input_ids=x,use_cache=False)
            require(y.past_key_values is None and state.names==order and y.logits.is_cuda
                    and y.logits.dtype==torch.float32,'incomplete projection traversal')
            scores=y.logits.cpu().numpy()
            require(scores.shape==(len(ARMS),40,32000) and np.isfinite(scores).all(),'wrong scores')
            arms={}
            for arm,z in zip(ARMS,scores,strict=True):
                err=None
                if arm in refs:
                    ref=refs[arm]
                    require(np.allclose(z,ref,rtol=.002,atol=.002) and np.array_equal(z.argmax(1),ref.argmax(1)),
                            'failed full-vocabulary control: '+case+' '+str(arm))
                    err=float(abs(z-ref).max())
                v=z[-1]
                arms[str(arm)]=dict(argmax=int(v.argmax()),rank=1+int((v>v[SPIKE]).sum()),
                                    gap=float(v[SPIKE])-float(v[13]),control_error=err)
            f=args.out/(case+'.npy')
            with f.open('xb') as dst:np.save(dst,scores,allow_pickle=False)
            result[case]=dict(arms=arms,scores=sha256_file(f),history=ids)
            print(case,'verified',flush=True)
    save(args.out/'summary.json',dict(spike=SPIKE_REPORT,tail=TAIL_REPORT,cost=cost,cases=result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('spike','tail','upper','matched','pilot','out'):p.add_argument(key,type=Path)
    run(p.parse_args())
