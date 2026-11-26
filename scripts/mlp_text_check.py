"""Four emitted tokens from the public CLI, checked by a separate causal dense forward."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

from budget_scope import cgroup, cold_private, save, witness
from embedding_row_pilot import WEIGHTS, require
from harpq.direct_head import MISTRAL_HEAD_PROBE
from harpq.embedding_rows import MISTRAL_INDEX
from harpq.integrity import sha256_file
from harpq.mistral_spec import PROMPT_IDS
from harpq.repaired_envelope import DEMAND_TABLE, PACKAGE
from mlp_stream_pilot import CAP, bound, read, write_scores
from packet_clock import check_builds, library


def emitted(events,host):
    require(len(events)==5 and events[-1]['event']=='done' and events[-1]['request']==0,'missing final event')
    tokens=[v['id'] for v in events[:-1]]
    require(events[:-1]==[dict(event='token',request=0,position=i,id=t) for i,t in enumerate(tokens,1)]
            and all(type(t) is int and 0<=t<32000 for t in tokens),'wrong ordered token stream')
    r=events[-1]['result'];steps=r['read_steps']
    require(r['token_ids']==tokens and r['model']=='mistral-repaired' and r['prompt_tokens']==len(PROMPT_IDS)
        and r['precision_policy']=='redistribute_mlp_w6' and r['eligible_prefixes']==[2,3]
        and r['cache_mib']==[1152,256 if host==2 else 1280] and r['aligned_read_budget_bytes']==CAP
        and r['output_head']['resident_matrix_bytes']==r['embedding_rows']['resident_table_bytes']==0
        and len(steps)==4,'wrong CLI precision profile')
    for j,s in enumerate(steps):
        mix=host==4 and j>0
        require(s['prefix']==(None if mix else 2) and s.get('policy')==('gate4_up6_down8' if mix else None)
            and not s['fallback_projections'] and s['charged']==s['completed']
            and s['completed']==(s['quotes'][2]-10485760 if mix else s['quotes'][1])
            and s['combined_charged']==s['completed']+s['row_io']['charged']+s['head_io']['charged']<=CAP,
            'wrong paid precision at token boundary')
    return tokens


def generate(a,*,trial_library=None,second_ram=False,request=None):
    cg=cgroup(a.host);probe=witness();check_builds(a.matched)
    bound(WEIGHTS/'receipt.json',PACKAGE);bound(a.index,MISTRAL_INDEX);bound(a.seal/'probe.json',MISTRAL_HEAD_PROBE)
    pages=cold_private(WEIGHTS,sorted(p for p in WEIGHTS.rglob('*') if p.is_file()))
    pages+=cold_private(a.index.parent,[a.index])+cold_private(a.seal,[a.seal/n for n in ('head.safetensors','probe.json')])
    events=a.out/'events.jsonl';ram=256 if a.host==2 else 1280
    lib=bound(*trial_library) if trial_library else library(a.matched,'canonical')
    require(not second_ram or trial_library,'unidentified second-stage library')
    prompt,limit,history=request or ('The sky is',4,False)
    require(request is None or trial_library and second_ram,'joint history request requires matched second-stage cache')
    stamps=[]
    with events.open('xb') as f:
        cmd=[sys.executable,'-u','scripts/generate_packed.py','--model','mistral-repaired','--library',str(lib),
             *(['--second-stage-ram'] if second_ram else []),'--assets',str(WEIGHTS.parent),'--redistribute-mlp-w6',
             '--aligned-read-budget-bytes',str(CAP),'--eligible-prefixes','2','3','--cache-mib','1152',str(ram),
             '--compact-ram','--extent-reads','--trusted-demand-sha256',DEMAND_TABLE,'--embedding-row-index',str(a.index),
             '--stream-output-head',str(a.seal),'--stream','--prompt',prompt,'--max-new-tokens',str(limit),
             *(['--history-verify'] if history else [])]
        if trial_library:
            start=perf_counter_ns()
            with subprocess.Popen(cmd,stdout=subprocess.PIPE) as job:
                for line in job.stdout:
                    stamps.append(perf_counter_ns()-start);f.write(line)
                if job.wait()!=0:raise subprocess.CalledProcessError(job.returncode,cmd)
        else:subprocess.run(cmd,stdout=f,check=True)
    records=[json.loads(line) for line in events.read_text().splitlines()]
    if request is None:tokens=emitted(records,a.host)
    else:
        from check_budget_history_cli import observed
        tokens=observed(records,limit)['token_ids']
    peak=int((cg/'memory.peak').read_text());oom=int(dict(l.split() for l in (cg/'memory.events').read_text().splitlines())['oom'])
    require(pages>0 and 0<peak<=a.host<<30 and not oom,'invalid text generation envelope')
    save(a.out/'text.json',dict(host=a.host,probe=probe,group=cg.name,peak=peak,oom=oom,pages=pages,
         **(dict(clock_ns=stamps,library=sha256_file(lib),second_ram=second_ram) if trial_library else {}),
         package=PACKAGE,tokens=tokens,events=sha256_file(events)))


def reference(a):
    import numpy as np
    import torch
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build
    device_settings();check_builds(a.matched);bound(WEIGHTS/'receipt.json',PACKAGE)
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong independent dense device')
    cases={};groups=set()
    with torch.inference_mode():
        net,state,order=build(WEIGHTS,True,None,library(a.matched,'canonical'))
        class Replay(torch.nn.Module):
            def __init__(self,n):super().__init__();self.n=n
            def forward(self,x):
                state.names.append(self.n)
                linear=state.one_matrix.linear
                p={'gate_proj':2,'down_proj':4}.get(self.n.split('.')[-1],3)
                if host==2 or p==2:return linear(self.n,x,2)
                return torch.cat([linear(self.n,x[:,:4],2),linear(self.n,x[:,4:],p)],dim=1)
        for n in order:
            parent,key=n.rsplit('.',1);setattr(net.get_submodule(parent),key,Replay(n))
        for host in (2,4):
            d=a.out/f'h{host}';r=read(d/'text.json');events=bound(d/'events.jsonl',r['events'])
            tokens=emitted([json.loads(line) for line in events.read_text().splitlines()],host)
            require(r['tokens']==tokens and r['group'] not in groups and r['host']==host and r['package']==PACKAGE
                 and r['probe']==[0,2,0] and not r['oom'] and 0<r['peak']<=host<<30,'wrong CLI source')
            groups.add(r['group']);state.names.clear()
            ids=[*PROMPT_IDS,*tokens[:-1]]
            y=net(input_ids=torch.tensor([ids],device='cuda'),use_cache=False)
            gold=y.logits[0].cpu().numpy()
            require(state.names==order and len(order)==224 and y.past_key_values is None and gold.shape==(7,32000)
                 and np.isfinite(gold).all() and gold[3:].argmax(-1).tolist()==tokens,'free-generation replay mismatch')
            cases[host]=dict(tokens=tokens,events=r['events'],dense_scores=write_scores(d/'gold.npy',gold),
                             peak=r['peak'],text_sha=sha256_file(d/'text.json'))
    save(a.out/'text-proof.json',dict(package=PACKAGE,prompt_ids=list(PROMPT_IDS),cases=cases))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('generate','ref'))
    cli.add_argument('out',type=Path);cli.add_argument('matched',type=Path);cli.add_argument('--host',type=int,choices=(2,4))
    cli.add_argument('--index',type=Path);cli.add_argument('--seal',type=Path)
    a=cli.parse_args();(generate if a.mode=='generate' else reference)(a)
