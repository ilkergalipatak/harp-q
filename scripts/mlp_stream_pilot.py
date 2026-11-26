"""Sealed, offline Mistral held-out row: native precision receipts and dense oracle."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from budget_scope import cgroup, cold_private, read_bytes, save, witness
from embedding_row_pilot import WEIGHTS, require
from harpq.direct_head import MISTRAL_HEAD_PROBE, generator_head
from harpq.embedding_rows import MISTRAL_INDEX, generator_rows
from harpq.forward_read_limit import ForwardReadLimit
from harpq.integrity import sha256_file
from harpq.mistral_spec import PROJECTIONS
from harpq.mlp_read_limit import DownReadLimit
from harpq.repaired_envelope import DEMAND_TABLE, PACKAGE
from packet_clock import PINS, check_builds, library

PANEL='695f24cec5dfe914646f973e2b51948258c48762d2e360e0fb29e9a1c4a5f32c'
PROOF='0c798f001be9d570b08ae23205119f2ab93c8c063cfa2ebb470a9d65bb9d5bd8'
SUMMARY='c159ef7df74ec8db5779350ec068570096dd95a7f7b2003e8f35ea8276c7dd86'
CAP=4<<30
HEAD=250<<20
LANES=('standard','down','down','standard')


def bound(path,digest):
    require(sha256_file(path)==digest,'changed source: '+str(path))
    return path


def read(path):return json.loads(path.read_bytes())


def inputs(hold):
    panel=read(bound(hold/'inputs/protocol.json',PANEL))
    proof=read(bound(hold/'proof.json',PROOF))
    require(proof['source']==SUMMARY and proof['gate']['pass'] and panel['model']==PACKAGE,'unapproved source policy')
    ids=np.load(bound(hold/'inputs/ids.npy',panel['files']['ids']),allow_pickle=False)
    require(ids.shape==(64,65) and ids.dtype==np.int64,'wrong panel IDs')
    return ids[0,:10].tolist()


def check_calls(calls,host,lane,step):
    require(host in (2,4) and lane in LANES and step in (0,1,2),'unknown case')
    expected=[]
    for i in range(32):
        for part in PROJECTIONS:
            prefix=2 if not step or host==2 else 3
            if prefix==3 and lane=='down':prefix={'mlp.gate_proj':2,'mlp.down_proj':4}.get(part,3)
            expected.append([f'model.layers.{i}.{part}',prefix])
    require(calls==expected,'native matrix identities/order or prefixes differ')
    return dict(Counter(p for _,p in calls))


def compare_packets(a,b,promoted):
    delta={k:a[k]-b[k] for k in ('ssd_physical','requests','ssd_logical','weight_h2d')}
    want=(10485760,1536,30720) if promoted else (0,0,0)
    require(tuple(delta[k] for k in ('ssd_physical','requests','ssd_logical'))==want,'packet delta differs')
    return delta


class ObserveNative:
    def __init__(self,session):self.session=session;self.calls=[]
    def project(self,n,x,r,p):
        self.calls.append([n,p])
        return self.session.project(n,x,r,p)
    def project_rows(self,n,x,r,p):
        self.calls.append([n,p])
        return self.session.project_rows(n,x,r,p)


def write_scores(path,data):
    with path.open('xb') as stream:np.save(stream,data,allow_pickle=False)
    return sha256_file(path)


def worker(a,*,native_build=None,second_ram=False):
    import torch
    from transformers.cache_utils import DynamicCache
    from harpq.torch_projection import ProjectionSession
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build
    cg=cgroup(a.host);probe=witness();device_settings()
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong device')
    ids=inputs(a.hold);check_builds(a.matched);lib=library(a.matched,'canonical')
    if native_build is not None:lib=bound(*native_build)
    require(not second_ram or native_build is not None,'second-stage trial requires identified new library')
    bound(WEIGHTS/'receipt.json',PACKAGE);bound(a.index,MISTRAL_INDEX);bound(a.seal/'probe.json',MISTRAL_HEAD_PROBE)
    pages=cold_private(WEIGHTS,sorted(p for p in WEIGHTS.rglob('*') if p.is_file()))
    pages+=cold_private(a.index.parent,[a.index])+cold_private(a.seal,[a.seal/n for n in ('head.safetensors','probe.json')])
    ram=(256 if a.host==2 else 1280)<<20;gpu=1152<<20
    limit=DownReadLimit(CAP,PACKAGE,second_ram=second_ram) if a.lane=='down' else ForwardReadLimit(CAP,[2,3])
    steps=[];outputs=[];initial=read_bytes()
    with torch.inference_mode(),ExitStack() as stack:
        store=stack.enter_context(generator_rows(a.index,'mistral-repaired',False,WEIGHTS,read_limit=limit))
        head=stack.enter_context(generator_head(a.seal))
        native=stack.enter_context(ProjectionSession(lib,WEIGHTS/'weights',gpu,ram,selective_base=True,
            compact_ram=True,reuse_stage_source=True,extent_reads=True,trusted_demand_sha256=DEMAND_TABLE,second_ram=second_ram))
        observer=ObserveNative(native);net,state,order=build(WEIGHTS,True,observer,lib,embedding_store=store,head_store=head)
        require(not hasattr(state,'one_matrix') and all(p.ndim==1 for p in net.parameters())
                and not list(net.lm_head.parameters()) and not list(net.model.embed_tokens.parameters())
                and store.payload_bytes==0,'resident matrix or eager row payload')
        state.prefill=True;cache=DynamicCache();ready=read_bytes()
        for j,values in enumerate((ids[:8],ids[8:9],ids[9:10])):
            inp=torch.tensor([values],device='cuda')
            observer.calls.clear();state.names.clear();state.counts.clear()
            old_h=net.lm_head.h2d_bytes;old_e=net.model.embed_tokens.h2d_bytes
            torch.cuda.synchronize();before=read_bytes();start=perf_counter_ns()
            result=limit.run(native,state,'decode' if j else 'prompt',(0,),len(values),
                lambda:net(input_ids=inp,past_key_values=cache,use_cache=True),
                row_request=store.request(values),head_request=head.request())
            torch.cuda.synchronize();elapsed=perf_counter_ns()-start;io=read_bytes()-before
            check_calls(observer.calls,a.host,a.lane,j)
            active=[*cache.key_cache,*cache.value_cache];pos=8+j;scores=result.logits[0]
            require(result.past_key_values is cache and cache.get_seq_length()==pos and len(active)==64 and
                    all(t.device==inp.device and t.dtype==torch.float32 and t.shape==(1,8,pos,128) for t in active)
                    and state.names==order and len(order)==224 and not state.counts['fallback_projections']
                    and scores.dtype==torch.float32 and scores.is_cuda and scores.shape==(len(values),32000)
                    and scores.isfinite().all().item(),'incomplete native forward')
            outputs.append(scores.cpu().numpy())
            steps.append(dict(ids=values,calls=list(observer.calls),counts=dict(state.counts),ledger=limit.steps[-1],
                  occupied=native.resident_bytes(),active_kv=sum(t.nbytes for t in active),elapsed_ns=elapsed,
                  process_read=io,embedding_h2d=net.model.embed_tokens.h2d_bytes-old_e,head_h2d=net.lm_head.h2d_bytes-old_h))
        peak=int((cg/'memory.peak').read_text());oom=int(dict(l.split() for l in (cg/'memory.events').read_text().splitlines())['oom'])
        require(0<peak<=a.host<<30 and not oom,'invalid memory enforcement')
        save(a.out/'run.json',dict(host=a.host,lane=a.lane,peak=peak,oom=oom,group=cg.name,probe=probe,pages=pages,
             steps=steps,scores=write_scores(a.out/'scores.npy',np.concatenate(outputs)),opening_read=ready-initial,
             package=PACKAGE,index=MISTRAL_INDEX,head=MISTRAL_HEAD_PROBE,panel=PANEL,library=sha256_file(lib),
             **({'second_ram':second_ram} if native_build is not None else {}),
             demand=DEMAND_TABLE,cap=CAP,cache_budget=[gpu,ram],memory=dict(state.memory),
             torch_peak=torch.cuda.max_memory_allocated(),torch_version=str(torch.__version__),cuda=torch.version.cuda))


def tight_oracle(a):
    import torch
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build
    device_settings();ids=inputs(a.hold);check_builds(a.matched);bound(WEIGHTS/'receipt.json',PACKAGE)
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong dense oracle host')
    with torch.inference_mode():
        net,state,order=build(WEIGHTS,True,None,library(a.matched,'canonical'));state.prefix=2
        y=net(input_ids=torch.tensor([ids],device='cuda'),use_cache=False)
        require(y.past_key_values is None and state.names==order and len(order)==224 and y.logits.is_cuda,
                'incomplete independent W4 oracle')
        gold=y.logits[0].cpu().numpy()
    require(gold.shape==(10,32000) and gold.dtype==np.float32 and np.isfinite(gold).all(),'invalid W4 logits')
    save(a.out/'w4.json',dict(panel=PANEL,ids=ids,package=PACKAGE,scores=write_scores(a.out/'w4.npy',gold)))


def parity(actual,gold):
    require(actual.shape==gold.shape and actual.dtype==gold.dtype==np.float32 and np.isfinite(actual).all()
            and np.isfinite(gold).all() and np.allclose(actual,gold,atol=.002,rtol=.002)
            and np.array_equal(actual.argmax(-1),gold.argmax(-1)),'full-vocabulary reference mismatch')
    return float(np.max(np.abs(actual-gold)))


def audit(a):
    ids=inputs(a.hold);summary=read(bound(a.hold/'scores/summary.json',SUMMARY));refs={}
    for lane in set(LANES):
        f=bound(a.hold/'scores'/(lane+'.npy'),summary['files'][lane])
        matrix=np.load(f,mmap_mode='r',allow_pickle=False)
        require(matrix.shape==(64,64,32000),'wrong dense held-out dimensions')
        refs[lane]=matrix[0,:10].copy()
    w4=read(a.out/'w4.json')
    require((w4['ids'],w4['package'],w4['panel'])==(ids,PACKAGE,PANEL),'wrong W4 oracle')
    low=np.load(bound(a.out/'w4.npy',w4['scores']),allow_pickle=False)
    require(low.shape==(10,32000),'wrong W4 score dimensions');parity(low[:8],refs['standard'][:8])
    reports={};groups=set()
    for h in (2,4):
        runs=[];cases=[]
        for i,lane in enumerate(LANES):
            d=a.out/f'h{h}-{i}-{lane}';r=read(d/'run.json')
            require((r['host'],r['lane'],r['panel'],r['package'],r['library'],r['head'],r['index'],r['demand'])
                 ==(h,lane,PANEL,PACKAGE,PINS['canonical'],MISTRAL_HEAD_PROBE,MISTRAL_INDEX,DEMAND_TABLE)
                 and r['cap']==CAP and r['cache_budget']==[1152<<20,(256 if h==2 else 1280)<<20]
                 and r['memory']['gpu_reserved']<=r['cache_budget'][0] and r['memory']['ram_reserved']<=r['cache_budget'][1]
                 and r['probe']==[0,2,0] and r['pages']>0 and not r['oom'] and 0<r['peak']<=h<<30
                 and r['group'] not in groups and len(r['steps'])==3,'source identity, resource envelope or group')
            groups.add(r['group'])
            actual=np.load(bound(d/'scores.npy',r['scores']),allow_pickle=False)
            err=parity(actual,low if h==2 else refs[lane])
            for j,(s,values) in enumerate(zip(r['steps'],(ids[:8],ids[8:9],ids[9:]),strict=True)):
                check_calls(s['calls'],h,lane,j)
                t=s['ledger'];counts=s['counts'];warm=h==4 and j!=0;mix=warm and lane=='down'
                rows=4096*len({p for v in values for p in range((104+16384*v)//4096,(103+16384*(v+1))//4096+1)})
                quotes=t['quotes'];p=3 if warm else 2;packet=quotes[p-1]-(10485760 if mix else 0)
                require(len(quotes)==4 and all(b-a==1897922560 for a,b in zip(quotes,quotes[1:]))
                    and t['combined_quotes']==[q+rows+HEAD for q in quotes]
                    and p==max(k for k in (2,3) if t['combined_quotes'][k-1]<=CAP)
                    and t['prefix']==(None if mix else p) and (not mix or (t['policy']=='gate4_up6_down8'
                    and t['ordinary_packet_quote']==quotes[2])) and s['ids']==values
                    and t['phase']==('decode' if j else 'prompt') and t['columns']==len(values)
                    and t['members']==[0] and s['active_kv']==262144*(8+j) and not t['fallback_projections']
                    and s['elapsed_ns']>0 and counts['ssd_physical']==t['charged']==t['completed']==packet
                    and t['combined_charged']==packet+rows+HEAD<=CAP and s['process_read']>=packet
                    and t['row_io']==dict(quoted=rows,charged=rows,returned=rows)
                    and t['head_io']==dict(quoted=HEAD,charged=HEAD,returned=HEAD,verified_slabs=250)
                    and s['embedding_h2d']==16384*len(values) and s['head_h2d']==HEAD,'joint source ledger or KV')
            cases.append(dict(lane=lane,report=sha256_file(d/'run.json'),scores=r['scores'],max_abs=err,
                         top1=actual.argmax(-1).tolist(),peak=r['peak'],torch_peak=r['torch_peak'],
                         steps=[dict(aligned=s['ledger']['combined_charged'],packet=s['counts']['ssd_physical'],
                            requests=s['counts']['requests'],weight_h2d=s['counts']['weight_h2d'],
                            process_read=s['process_read'],elapsed_ns=s['elapsed_ns']) for s in r['steps']]))
            runs.append(r)
        require(cases[0]['scores']==cases[3]['scores'] and cases[1]['scores']==cases[2]['scores']
                and (h!=2 or cases[0]['scores']==cases[1]['scores']),'repeat or tight-control logits changed')
        pairs=[[compare_packets(s['counts'],t['counts'],h==4 and j>0) for j,(s,t) in
                enumerate(zip(runs[x]['steps'],runs[y]['steps'],strict=True))] for x,y in ((0,1),(3,2))]
        reports[h]=dict(cases=cases,standard_minus_down=pairs)
    save(a.out/'audit.json',dict(panel=PANEL,summary=SUMMARY,proof=PROOF,w4=w4['scores'],hosts=reports))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('worker','oracle','audit'));cli.add_argument('out',type=Path)
    cli.add_argument('hold',type=Path);cli.add_argument('matched',type=Path)
    cli.add_argument('--index',type=Path);cli.add_argument('--seal',type=Path)
    cli.add_argument('--host',type=int,choices=(2,4));cli.add_argument('--lane',choices=set(LANES))
    args=cli.parse_args();{'worker':worker,'oracle':tight_oracle,'audit':audit}[args.mode](args)
