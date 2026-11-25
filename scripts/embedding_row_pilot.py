"""Offline full Mistral W4 comparison. Run each lane in its own measured no-swap/MPS envelope."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from budget_scope import cgroup,cold_private,read_bytes,save,witness
from harpq.embedding_rows import NAME,MISTRAL_INDEX,MISTRAL_SHAPE,MISTRAL_SOURCE,RowStore
from harpq.integrity import sha256_file
from harpq.repaired_envelope import PACKAGE,DEMAND_TABLE,UPPER_IDS


WEIGHTS=Path('/home/ilkergalipatak/harpq-budget.Q3WGPJ/fixtures/full')
IDS=Path('/home/ilkergalipatak/harpq-upper-test.IIZMMv/inputs/ids.npy')
DENSE=Path('/home/ilkergalipatak/harpq-response32.1FJege/proof/dense/row31.npy')
LIB=Path('/home/ilkergalipatak/harpq-authclock.wDE0M9/helper/native/cuda/libharpq_torch_projection.so')
LANES={'resident':256,'rows':256,'reinvest':704}


def require(ok,msg):
    if not ok:raise ValueError(msg)


def dense_prefix(x):
    require(x.shape==(1,47,32000) and x.dtype=='float32','wrong dense reference batch, sequence or vocabulary')
    return x[0,:19]


def worker(lane,index,out,joint_host_gib=None):
    import numpy as np
    import torch
    from transformers.cache_utils import DynamicCache
    from harpq.torch_projection import ProjectionSession
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build
    from harpq.direct_embedding import DirectRows
    from harpq.forward_read_limit import ForwardReadLimit
    ram=1280 if joint_host_gib==4 else 256
    cg=cgroup(joint_host_gib or 2); probe=witness();device_settings()
    reads=ForwardReadLimit(4<<30,[2,3]) if joint_host_gib else None
    reader=DirectRows if reads else RowStore
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090' and sha256_file(LIB)==
            '472a8840360225dbacfe3879aba54f70c174a47db15ac210db06dff2c451582d','wrong native target')
    require(sha256_file(WEIGHTS/'receipt.json')==PACKAGE and sha256_file(IDS)==UPPER_IDS,'wrong package or inputs')
    ids=np.load(IDS,allow_pickle=False)[31,:16].tolist()
    pages=cold_private(WEIGHTS,sorted(f for f in WEIGHTS.rglob('*') if f.is_file()))
    index_pages=cold_private(index.parent,[index])
    initial=read_bytes()
    with torch.inference_mode(), ExitStack() as stack:
        store=None if lane=='resident' else stack.enter_context(reader(
            WEIGHTS/'shared'/(NAME+'.safetensors'),index,MISTRAL_INDEX,MISTRAL_SOURCE,MISTRAL_SHAPE))
        session=stack.enter_context(ProjectionSession(LIB,WEIGHTS/'weights',LANES[lane]<<20,ram<<20,
            selective_base=True,compact_ram=True,reuse_stage_source=True,extent_reads=True,
            trusted_demand_sha256=DEMAND_TABLE))
        net,state,order=build(WEIGHTS,True,session,LIB,embedding_store=store)
        entry=net.model.embed_tokens; resident=sum(p.nbytes for p in entry.parameters())
        require(resident==(524288000 if store is None else 0) and net.lm_head.weight.nbytes==524288000,
                'unexpected embedding or output-head residency')
        require(store is None or store.payload_bytes==0,'eager row payload')
        state.prefill=True;state.prefix=2;cache=DynamicCache();steps=[];logits=[];tokens=[]
        ready=read_bytes()
        for j in range(5):
            values=ids[:8] if j==0 else ids[8:] if j==1 else tokens[-1:]
            inp=torch.tensor([values],device='cuda')
            state.names.clear();state.counts.clear()
            old_io=read_bytes();old_rows=0 if store is None else store.payload_bytes
            def forward():return net(input_ids=inp,past_key_values=cache,use_cache=True)
            if reads is None:res=forward()
            else:res=reads.run(session,state,'prompt' if j<2 else 'decode',(0,),len(values),forward,
                               row_request=None if store is None else store.request(values))
            scores=res.logits[0]; require(state.names==order and len(order)==224 and res.past_key_values is cache
                and not state.counts['fallback_projections'] and scores.is_cuda and scores.isfinite().all().item(),
                'incomplete full-model forward')
            active=[*cache.key_cache,*cache.value_cache]; pos=(8,16,17,18,19)[j]
            require(len(active)==64 and all(t.is_cuda and t.shape==(1,8,pos,128) for t in active),'wrong GPU KV')
            logits.append(scores.cpu().numpy())
            if j:tokens.append(int(scores[-1].argmax().item()))
            steps.append(dict(ids=values,counts=dict(state.counts),occupied=session.resident_bytes(),
                **({'ledger':reads.steps[-1]} if reads is not None else {}),
                row_bytes=0 if store is None else store.payload_bytes-old_rows,process_bytes=read_bytes()-old_io,
                active_kv=sum(t.nbytes for t in active)))
        scores=np.concatenate(logits); np.save(out/'scores.npy',scores,allow_pickle=False)
        save(out/'run.json',dict(lane=lane,cache_mib=[LANES[lane],ram],receipt=PACKAGE,lib=sha256_file(LIB),
            **(dict(host_gib=joint_host_gib,aligned_cap=reads.limit,eligible=list(sorted(reads.prefixes)),
                    row_index=MISTRAL_INDEX if store is not None else None) if reads else {}),
            group=cg.name,peak=int((cg/'memory.peak').read_text()),oom=int(dict(line.split() for line in
            (cg/'memory.events').read_text().splitlines())['oom']),probe=probe,pages=pages,index_pages=index_pages,
            open_io=ready-initial,token_ids=tokens,steps=steps,embedding_resident=resident,
            embedding_h2d=resident if store is None else entry.h2d_bytes,torch_peak=torch.cuda.max_memory_allocated(),
            peaks=dict(state.memory),scores=sha256_file(out/'scores.npy')))


def audit(out):
    import numpy as np
    require(sha256_file(DENSE)=='762f20cb65fa3a148cd27957ded6df14d3f6d391413cfad039c06bfaea3cd32c',
            'wrong independent dense oracle')
    gold=dense_prefix(np.load(DENSE,allow_pickle=False));base=None;runs={};groups=set()
    for lane,gpu in LANES.items():
        d=out/lane;r=json.loads((d/'run.json').read_bytes());file=d/'scores.npy'
        require(sha256_file(file)==r['scores'] and r['lane']==lane and r['cache_mib']==[gpu,256]
                and r['receipt']==PACKAGE and r['probe']==[0,2,0] and r['oom']==0 and 0<r['peak']<=2<<30
                and r['group'] not in groups,'invalid run or resource envelope')
        groups.add(r['group']);score=np.load(file,allow_pickle=False)
        require(score.shape==gold.shape==(19,32000) and np.allclose(score,gold,rtol=.002,atol=.002)
                and np.array_equal(score.argmax(-1),gold.argmax(-1)) and r['token_ids']==gold.argmax(-1)[15:].tolist(),
                'wrong greedy stream or independent dense scores')
        if base is None:base=score
        require(np.array_equal(base,score),'placement changed output')
        ids=np.load(IDS,allow_pickle=False)[31,:16].tolist()
        expected=[ids[:8],ids[8:],*[[i] for i in r['token_ids'][:3]]]
        require([s['ids'] for s in r['steps']]==expected,'wrong model history')
        for s in r['steps']:
            require(s['row_bytes']==(0 if lane=='resident' else 16384*len(set(s['ids'])))
                    and s['process_bytes']>=s['counts']['ssd_physical'],'wrong row I/O or packet reads')
        require(r['embedding_h2d']==(524288000 if lane=='resident' else 19*16384),'wrong embedding H2D')
        runs[lane]=r
    for a,b in zip(runs['resident']['steps'],runs['rows']['steps'],strict=True):
        require(a['counts']==b['counts'] and a['occupied']==b['occupied'],'row-only arm changed projection path')
    savings=[]
    for a,b in zip(runs['rows']['steps'][1:],runs['reinvest']['steps'][1:],strict=True):
        savings.append(a['counts']['ssd_physical']-b['counts']['ssd_physical'])
    require(runs['rows']['torch_peak']+490*(1<<20)<runs['resident']['torch_peak']
            and min(savings)>=200<<20,'memory or warm traffic gate missed')
    return dict(runs=runs,warm_projection_savings=savings,dense=sha256_file(DENSE),pin=MISTRAL_INDEX)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=(*LANES,'audit'))
    p.add_argument('index',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--joint-host-gib',type=int,choices=(2,4));a=p.parse_args()
    if a.mode=='audit':save(a.out/'audit.json',audit(a.out))
    else:worker(a.mode,a.index,a.out,a.joint_host_gib)
