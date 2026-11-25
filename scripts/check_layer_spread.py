"""Offline 4-token public-generator test and independent dense replay on Ubuntu/4090."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from budget_scope import cgroup,cold_private,save,witness
from embedding_row_pilot import LIB,WEIGHTS,require
from harpq.embedding_rows import MISTRAL_INDEX
from harpq.integrity import sha256_file
from harpq.mistral_spec import PROMPT_IDS
from harpq.repaired_envelope import DEMAND_TABLE,PACKAGE
from row_clock_run import LIB_SHA

CAP=4<<30
UNIT=59310080


def expected(host,cold):
    require(host in (2,4),'invalid host envelope')
    # Frozen independently of the production selector and current native report.
    if cold:return list(range(0,32,4)),3795845120
    if host==4:return list(range(32)),1897922560
    return sorted([*range(0,32,2),1,5,9,13,17,21,25]),2906316800


def verify_step(host,cold,ids,s):
    chosen,base=expected(host,cold);n=len(chosen)
    pages={p for i in ids for p in range((104+16384*i)//4096,(103+16384*(i+1))//4096+1)}
    rows=4096*len(pages);returned=sum(min(4096,104+32000*16384-p*4096) for p in pages)
    quotes=[base+(i-1)*32*UNIT for i in range(4)]
    charge=base+n*UNIT
    require(s['w6_layers']==chosen and s['prefix']==(3 if n==32 else None)
            and s['layer_stage_bytes']==UNIT and s['quotes']==quotes and not s['fallback_projections']
            and s['combined_quotes']==[v+rows for v in quotes]
            and s['completed']==s['charged']==s['packet_quote']==charge and s['combined_charged']==charge+rows<=CAP
            and (n==32 or charge+rows+UNIT>CAP) and s['row_io']==dict(quoted=rows,charged=rows,returned=returned)
            and (s['phase'],s['members'],s['columns'])==('prompt' if cold else 'decode',[0],len(ids)),
            'wrong per-layer schedule, input rows or packet reservation')


def worker(host,index,out):
    import numpy as np
    import torch
    from generate_packed import open_generator
    cg=cgroup(host);probe=witness()
    require(sha256_file(WEIGHTS/'receipt.json')==PACKAGE and sha256_file(index)==MISTRAL_INDEX
            and sha256_file(LIB)==LIB_SHA and torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong sources')
    pages=cold_private(WEIGHTS,sorted(f for f in WEIGHTS.rglob('*') if f.is_file()))
    index_pages=cold_private(index.parent,[index])
    a=SimpleNamespace(model='mistral-repaired',prefix=2,assets=WEIGHTS.parent,library=LIB,budget=None,
        cache_mib=[704,256 if host==2 else 1280],context_limit=32,max_new_tokens=4,prompt_rows=8,
        aligned_read_budget_bytes=CAP,eligible_prefixes=[2,3],compact_ram=True,extent_reads=True,
        trusted_demand_sha256=DEMAND_TABLE,embedding_row_index=index,spread_w6_layers=True)
    history=[];scores=[];tokens=[]
    def observe(x,y):
        require(x.is_cuda and y.is_cuda and y.dtype==torch.float32,'wrong CUDA tensors')
        history.append(x[0].tolist());scores.append(y[0].cpu().numpy())
    with open_generator(a,observe_forward=observe) as infer:r=infer('The sky is',tokens.append)
    require(tokens==r['token_ids'] and len(tokens)==4 and 2 not in tokens[:-1] and
            history==[list(PROMPT_IDS),*[[i] for i in tokens[:-1]]],'incomplete stream or different prompt')
    for i,(ids,s) in enumerate(zip(history,r['read_steps'],strict=True)):
        verify_step(host,i==0,ids,s)
    for phase,part in [('prompt',r['read_steps'][:1]),('decode',r['read_steps'][1:])]:
        require(r['traffic'][phase]['ssd_physical']==sum(s['completed'] for s in part),'wrong native read counter')
    require(r['embedding_rows']==dict(index_sha256=MISTRAL_INDEX,resident_table_bytes=0,
        payload_bytes=7*16384,h2d_bytes=7*16384,
        aligned_submitted_bytes=sum(s['row_io']['charged'] for s in r['read_steps'])),'wrong row transfers')
    raw=np.concatenate(scores)
    require(raw.shape==(7,32000) and np.isfinite(raw).all() and raw[3:].argmax(-1).tolist()==tokens,'bad scores')
    with (out/'scores.npy').open('xb') as f:np.save(f,raw,allow_pickle=False)
    peak=int((cg/'memory.peak').read_text());oom=int(dict(l.split() for l in (cg/'memory.events').read_text().splitlines())['oom'])
    require(pages>0 and index_pages>0 and 0<peak<=host<<30 and not oom,'invalid envelope')
    save(out/'run.json',dict(host=host,result=r,history=history,group=cg.name,peak=peak,oom=oom,probe=probe,
         package=PACKAGE,index=MISTRAL_INDEX,library=LIB_SHA,pages=pages,index_pages=index_pages,
         scores=sha256_file(out/'scores.npy')))


def replay(out):
    import numpy as np
    import torch
    from mistral_mixed_inputs import device_settings
    from replay_read_limit import ScheduledDense
    from run_mistral_pilot import build
    require(sha256_file(WEIGHTS/'receipt.json')==PACKAGE and sha256_file(LIB)==LIB_SHA
            and torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong reference environment')
    device_settings();reports={}
    with torch.inference_mode():
        net,state,order=build(WEIGHTS,True,None,LIB)
        # Different layers use different position-wise histories in one causal dense pass.
        class LayerDense(ScheduledDense):
            def forward(self,x):
                i=int(self.name.split('.')[2])
                self.state.dense_spans=[(0,4,3 if i in cold else 2),(4,7,3 if i in warm else 2)]
                return super().forward(x)
        for name in order:
            parent,key=name.rsplit('.',1);setattr(net.get_submodule(parent),key,LayerDense(name,state))
        for host in (2,4):
            d=out/f'h{host}';r=json.loads((d/'run.json').read_bytes());res=r['result'];tokens=res['token_ids']
            require(r['host']==host and r['scores']==sha256_file(d/'scores.npy') and r['probe']==[0,2,0]
                    and not r['oom'] and r['history']==[list(PROMPT_IDS),*[[i] for i in tokens[:-1]]],
                    'invalid native evidence')
            cold=expected(host,True)[0];warm=expected(host,False)[0];state.names.clear()
            y=net(input_ids=torch.tensor([[*PROMPT_IDS,*tokens[:-1]]],device='cuda'),use_cache=False)
            require(y.past_key_values is None and state.names==order and len(order)==224,'wrong reference forward')
            gold=y.logits[0].cpu().numpy();native=np.load(d/'scores.npy',allow_pickle=False)
            require(native.shape==gold.shape==(7,32000) and np.isfinite(gold).all()
                    and np.isfinite(native).all() and np.allclose(gold,native,rtol=.002,atol=.002)
                    and np.array_equal(gold.argmax(-1),native.argmax(-1)) and gold[3:].argmax(-1).tolist()==tokens,
                    'independent mixed-precision history mismatch')
            with (d/'gold.npy').open('xb') as f:np.save(f,gold,allow_pickle=False)
            reports[host]=dict(tokens=tokens,dense=sha256_file(d/'gold.npy'),native=r['scores'],
                report=sha256_file(d/'run.json'),max_abs=float(abs(gold-native).max()),peak=r['peak'],
                layers=[len(s['w6_layers']) for s in res['read_steps']],
                charged=[s['combined_charged'] for s in res['read_steps']])
    save(out/'audit.json',reports)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('worker','replay'))
    p.add_argument('out',type=Path);p.add_argument('--index',type=Path);p.add_argument('--host',type=int,choices=(2,4))
    a=p.parse_args()
    if a.mode=='worker':worker(a.host,a.index,a.out)
    else:replay(a.out)
