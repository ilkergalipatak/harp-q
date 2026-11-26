"""Descriptive source-checkpoint fidelity on the four validated Mistral histories. Never timed."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess

import numpy as np
from audit_packet_clock import audit as clock_audit,read
from budget_scope import save
from embedding_row_pilot import require
from harpq.confirmation import first_difference
from harpq.generation_quality import conditional_choices
from harpq.integrity import sha256_file
from harpq.memory_envelope import sustained_stop
from harpq.mistral_quality import RECEIPT_SHA,token_losses
from harpq.mistral_spec import REVISION,SHARDS
from packet_clock import PINS,check_builds,library
from replay_packet_clock import compare


def check_shape(prompt,tokens,x):
    sustained_stop(tokens)
    require(2<=len(prompt)<=96 and prompt[0]==1 and all(type(i) is int and 0<=i<32000 for i in prompt)
            and x.shape==(len(prompt)-1+len(tokens),32000) and x.dtype==np.float32 and np.isfinite(x).all(),
            'wrong causal input or source scores')


def shared_decisions(prompt,low,high,a,b):
    check_shape(prompt,low,a);check_shape(prompt,high,b)
    n=min(len(low),len(high),first_difference(low,high) or len(low));end=len(prompt)-1+n
    require(np.allclose(a[:end],b[:end],rtol=.002,atol=.002) and
            np.array_equal(a[:end].argmax(-1),b[:end].argmax(-1)),'original changed on a common history')
    return n


def history_metrics(prompt,tokens,native,original,n):
    for x in (native,original):check_shape(prompt,tokens,x)
    k=len(prompt)-1;labels=np.asarray(prompt[1:])[None,:]
    require(1<=n<=len(tokens),'invalid shared prefix')
    return dict(prompt_targets=k,native_prompt_nll=float(token_losses(native[None,:k],labels).mean()),
                original_prompt_nll=float(token_losses(original[None,:k],labels).mean()),
                own=conditional_choices(native[k:],original[k:],tokens),shared_count=n,
                shared=conditional_choices(native[k:k+n],original[k:k+n],tokens[:n]))


def inputs(study):
    parent=study/'audit.json';dense=study/'dense/summary.json';r=read(parent);s=read(dense);pin=sha256_file(parent)
    require(json.loads(json.dumps(clock_audit(study/'panel')))==r and s['audit']==pin and len(s['replays'])==4,
            'wrong timed or dense parent')
    selected={}
    for i,run in enumerate(r['runs']):
        p,h,rep,arm=run['case']
        if arm!='generic' or rep!=0:continue
        d=next(t for t in s['replays'] if (t['prompt'],t['host'])==(p,h))
        path=study/'panel'/f'case-{i:02d}'/'scores.npy';gold=study/'dense'/f'p{p}-h{h}.npy'
        require(sha256_file(path)==d['native']==run['scores'] and sha256_file(gold)==d['gold'],'wrong native or dense scores')
        a=np.load(path,mmap_mode='r',allow_pickle=False);ids=r['prompt_ids'][p];tokens=run['tokens']
        err=compare(np.load(gold,mmap_mode='r',allow_pickle=False),a,len(ids),tokens)
        require(err==d['max_abs'] and d['positions']==len(a) and d['tokens']==len(tokens),'dense witness disagrees')
        selected[p,h]=(ids,tokens,a)
    require(set(selected)=={(p,h) for p in (0,1) for h in (2,4)},'wrong prompt/budget coverage')
    return selected,dict(audit=pin,dense=sha256_file(dense),source=RECEIPT_SHA,revision=REVISION,
                         shards={n:sha for n,(_,sha) in SHARDS.items()},library=PINS['generic'])


def score(study,pilot,matched,out):
    import torch
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build
    from run_mistral_quality import OriginalWeights
    require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
            text=True).strip() and torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','GPU busy or wrong hardware')
    runs,pins=inputs(study);check_builds(matched)
    require(sha256_file(pilot/'full/receipt.json')==RECEIPT_SHA,'wrong original model package')
    device_settings();out.mkdir(mode=0o700);files={}
    with ExitStack() as stack,torch.inference_mode():
        src=OriginalWeights(pilot/'assets',stack);net,state,order=build(pilot/'full',True,None,library(matched,'generic'),oracle_source=src)
        state.prefix=0
        seq={k:ids+t[:-1] for k,(ids,t,_) in runs.items()}
        for length in sorted({len(ids) for ids in seq.values()}):
            keys=[k for k,ids in seq.items() if len(ids)==length];state.names.clear()
            y=net(input_ids=torch.tensor([seq[k] for k in keys],device='cuda'),use_cache=False)
            require(y.past_key_values is None and state.names==order and len(order)==224 and y.logits.is_cuda
                    and y.logits.dtype==torch.float32 and y.logits.shape==(len(keys),length,32000),
                    'incomplete original-checkpoint traversal')
            for (p,h),raw in zip(keys,y.logits.cpu().numpy(),strict=True):
                f=out/f'p{p}-h{h}.npy'
                with f.open('xb') as stream:np.save(stream,raw,allow_pickle=False)
                files[f.name]=sha256_file(f)
        require(src.dtypes and src.dtypes<={'torch.bfloat16','torch.float16'},'not source precision')
    save(out/'receipt.json',dict(pins=pins,files=files,source_dtypes=sorted(src.dtypes),
         gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda))


def audit(study,out):
    runs,pins=inputs(study);receipt=read(out/'receipt.json')
    require(receipt['pins']==pins and set(receipt['files'])=={f'p{p}-h{h}.npy' for p,h in runs} and
            receipt['gpu']=='NVIDIA GeForce RTX 4090' and receipt['source_dtypes'] and
            set(receipt['source_dtypes'])<={'torch.bfloat16','torch.float16'},'wrong original-checkpoint receipt')
    result={}
    for p in (0,1):
        teacher={}
        for h in (2,4):
            f=out/f'p{p}-h{h}.npy';require(sha256_file(f)==receipt['files'][f.name],'changed original scores')
            teacher[h]=np.load(f,mmap_mode='r',allow_pickle=False)
        ids,low,_=runs[p,2];ids2,high,_=runs[p,4];require(ids==ids2,'different prompts')
        n=shared_decisions(ids,low,high,teacher[2],teacher[4])
        for h in (2,4):
            result[f'p{p}-h{h}']=history_metrics(*runs[p,h],teacher[h],n)
    return dict(pins=pins,receipt=sha256_file(out/'receipt.json'),cases=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['score','audit'])
    for k in ('study','out','report'):p.add_argument(k,type=Path)
    p.add_argument('--pilot',type=Path);p.add_argument('--matched',type=Path);a=p.parse_args()
    if a.mode=='score':
        if not a.pilot or not a.matched:p.error('score requires --pilot and --matched')
        score(a.study,a.pilot,a.matched,a.out)
    save(a.report,audit(a.study,a.out))
