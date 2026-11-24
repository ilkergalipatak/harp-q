"""Offline TinyLlama pilot: separate reference, streaming, timing and comparison processes."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import numpy as np
from harpq.integrity import sha256_file
from harpq.streamed_protocol import BUDGETS, CASES, PROMPTS, compare, schedule


def save(path,value): path.write_text(json.dumps(value,sort_keys=True,allow_nan=False)+'\n')
def read(path): return json.loads(path.read_text())
def slug(case): return '-'.join(map(str,case))


def generate(model,case,out,mode,trace=False,control=False):
    import torch
    from transformers.cache_utils import DynamicCache
    i,policy,b=case
    prompt=PROMPTS[i]
    cache=DynamicCache()
    ids=torch.tensor(prompt,device='cuda',dtype=torch.long)
    ids=ids.view(1,-1)
    states=[]; tokens=[]; steps=[]; intervals=[]
    correctness=mode in ('reference','stream')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started=last=time.perf_counter()
    if trace: torch.cuda.cudart().cudaProfilerStart()
    for j,p in enumerate(schedule(prompt,policy)):
        x=ids[:,j:j+1] if j<len(prompt) else next_id
        model.select(p)
        model.names.clear(); model.counts.clear()
        result=model.net(input_ids=x,past_key_values=cache,use_cache=True,return_dict=True)
        cache=result.past_key_values
        logits=result.logits.view(-1)
        if (model.session is not None or model.one_matrix is not None) and model.names!=model.order:
            raise ValueError('missing, duplicated or reordered projections')
        kv=tuple(cache.key_cache)+tuple(cache.value_cache)
        if (len(kv)!=44 or any(t.shape!=(1,4,j+1,64) or t.dtype!=torch.float32 or
                t.device!=logits.device for t in kv) or logits.numel()!=32000 or not logits.is_cuda):
            raise ValueError('invalid KV or logits')
        if control and j==0: kv[0].cpu()  # deliberate copy leak inside the trace range only
        if j>=len(prompt)-1:
            next_id=logits.argmax().view(1,1)
            tokens.append(next_id.item())
            now=time.perf_counter(); intervals.append(now-last); last=now
        if correctness: states.append(logits.detach().cpu().numpy().copy())
        steps.append(dict(prefix=p,kv_tokens=j+1,kv_bytes=sum(t.untyped_storage().nbytes() for t in kv),
                          projections=len(model.names),counters=dict(model.counts)))
    torch.cuda.synchronize()
    if trace: torch.cuda.cudart().cudaProfilerStop()
    if correctness: np.save(out/(slug(case)+'.npy'),np.stack(states),allow_pickle=False)
    report=dict(case=case,prompt=prompt,tokens=tokens,steps=steps,mode=mode,eos_positions=[k for k,t in enumerate(tokens) if t==2],
        memory=dict(native_peaks=model.memory,torch_allocated=torch.cuda.max_memory_allocated(),
        torch_reserved=torch.cuda.max_memory_reserved(),process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        intervals_s=intervals if mode=='traffic' and not trace else None,
        elapsed_s=time.perf_counter()-started, independent_profile=trace, positive_control=control)
    save(out/(slug(case)+'.json'),report)
    print(mode,case,tokens,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',required=True,choices=['reference','stream','traffic','audit'])
    for name in ('prepared','output','library','oracle','stream'):
        p.add_argument('--'+name,type=Path,required=name in ('output',))
    p.add_argument('--case',type=int,choices=range(9))
    p.add_argument('--one-matrix-reference',action='store_true',
                   help='reference process only: retain packed CPU stages and one dense GPU weight buffer')
    p.add_argument('--profile',action='store_true')
    p.add_argument('--positive-control',action='store_true')
    a=p.parse_args()
    if a.one_matrix_reference and a.mode!='reference': p.error('--one-matrix-reference requires --mode reference')
    if a.mode=='audit':
        a.output.mkdir(mode=0o700)
        rows=[]
        for case in CASES:
            ref=slug((*case[:2],'reference')); test=slug(case)
            r=read(a.oracle/(ref+'.json')); s=read(a.stream/(test+'.json'))
            if (s['case']!=list(case) or s['mode']!='stream' or r['mode']!='reference' or
                s['prompt']!=list(PROMPTS[case[0]]) or s['prompt']!=r['prompt'] or
                [v['prefix'] for v in s['steps']]!=schedule(s['prompt'],case[1]) or
                [(v['prefix'],v['kv_bytes']) for v in r['steps']]!=[(v['prefix'],v['kv_bytes']) for v in s['steps']]
                or any(v['projections']!=154 for v in s['steps'])): raise ValueError('incorrect case history')
            evidence=compare(np.load(a.oracle/(ref+'.npy')),np.load(a.stream/(test+'.npy')),
                             r['tokens'],s['tokens'],s['prompt'])
            rows.append(dict(case=case,tokens=s['tokens'],**evidence))
        save(a.output/'summary.json',rows); print(json.dumps(rows)); return
    if not a.prepared or (a.mode!='reference' and not a.library): p.error('missing prepared assets/library')
    if (a.profile or a.positive_control) and (a.mode!='traffic' or a.case is None or (a.positive_control and not a.profile)):
        p.error('trace exactly one traffic case; positive control requires profiler')
    a.output.mkdir(mode=0o700,exist_ok=a.case is not None)
    if a.mode!='reference' and a.case is None:
        for idx in range(len(CASES)):
            subprocess.run([sys.executable,__file__,*sys.argv[1:],'--case',str(idx)],check=True)
        return
    cases=[CASES[a.case]] if a.case is not None else list(dict.fromkeys((i,p,'reference') for i,p,_ in CASES))
    if a.mode=='reference' and a.case is not None:
        cases=[(*cases[0][:2],'reference')]
    if any((a.output/(slug(c)+'.json')).exists() for c in cases): raise FileExistsError('case already recorded')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    os.environ['HF_HUB_OFFLINE']='1'
    import torch, transformers
    from harpq.streamed_tinyllama import PilotModel
    from harpq.torch_projection import ProjectionSession
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    start=time.perf_counter()
    session=(nullcontext(None) if a.mode=='reference' else
             ProjectionSession(a.library,a.prepared/'weights',*BUDGETS[cases[0][2]]))
    with session as active, torch.inference_mode():
        model=PilotModel(a.prepared,active)
        if a.mode=='reference': model.prepare_dense(a.prepared,one_matrix=a.one_matrix_reference)
        manifest=read(a.prepared/'weights'/'manifest.json')
        save(a.output/(slug(cases[0])+'.environment.json'),dict(torch=torch.__version__,cuda=torch.version.cuda,
            transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),eager=True,dtype='float32',
            deterministic=True,tf32=False,batch=1,warmup=0,setup_s=time.perf_counter()-start,
            open_hash_bytes=sum(e['size'] for e in manifest['packs'])+manifest['index']['size'],
            prepared_receipt_sha256=sha256_file(a.prepared/'receipt.json'),shared_bytes=524656640,
            bridge_sha256=sha256_file(a.library) if a.library else None,
            oracle_storage=(dict(layout='one-matrix',gpu_dense_weight_bytes=model.one_matrix.weight_buffer.nbytes,
                cpu_packed_bytes=model.one_matrix.source.packed_bytes) if model.one_matrix is not None else
                dict(layout='resident') if a.mode=='reference' else None)))
        for case in cases: generate(model,case,a.output,a.mode,a.profile,a.positive_control)


if __name__=='__main__': main()
