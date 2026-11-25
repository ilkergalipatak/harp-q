"""Capped RTX worker: two independent input streams through the normal packet projection path."""
from pathlib import Path
import sys
import time
from budget_scope import read_bytes,save,witness


def run():
    root,library,out=map(Path,sys.argv[1:4])
    launch,width=map(int,sys.argv[4:])
    probe=witness()
    import numpy as np
    import torch
    from harpq.integrity import sha256_file
    from harpq.mistral_quality import RECEIPT_SHA
    from harpq.request_cohort import generate_cohort
    from harpq.torch_projection import ProjectionSession
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build
    wire=list(map(int,sys.stdin.read().split()))
    if (len(wire)!=32 or min(wire)<0 or max(wire)>=32000 or width not in (1,2)
            or sha256_file(root/'receipt.json')!=RECEIPT_SHA):raise ValueError('bad cohort input')
    ids=[wire[:16],wire[16:]]
    device_settings()
    with torch.inference_mode(), ProjectionSession(library,root/'weights',256<<20,1280<<20,
            selective_base=True,compact_ram=True,reuse_stage_source=True) as session:
        net,state,order=build(root,True,session,library)
        state.prefill=True;state.prefix=3
        if len(order)!=224 or net.config.eos_token_id!=2:raise ValueError('wrong model')
        rows=[[],[]];steps=[];events=[]
        torch.cuda.synchronize();ready=time.monotonic_ns();initial=read_bytes()
        def observe(phase,members,pos,logits,cache):
            kv=tuple(cache.key_cache)+tuple(cache.value_cache)
            if len(kv)!=64 or any(t.shape!=(len(members),8,pos,128) or t.device!=logits.device
                    or t.dtype!=torch.float32 for t in kv):raise ValueError('KV placement or isolation changed')
            for j,request in enumerate(members):rows[request].append(logits[j])
            steps.append(dict(phase=phase,members=members,position=pos,columns=logits.shape[1],
                              kv_bytes=sum(t.nbytes for t in kv),counts=dict(state.counts),
                              io=read_bytes(),occupied=session.resident_bytes(),opens=session.direct_source_opens()))
        def emit(request,token):
            ev=[request,token,time.monotonic_ns()]
            events.append(ev);print(*ev,flush=True)
        outputs=generate_cohort(net,state,order,ids,width=width,prompt_rows=8,new_tokens=4,limit=256,
                                eos=2,emit=emit,observe=observe)
        np.save(out/'logits.npy',torch.stack([torch.cat(seq) for seq in rows]).cpu().numpy(),allow_pickle=False)
        save(out/'cohort.json',dict(width=width,probe=probe,launch=launch,ready=ready,io=initial,steps=steps,
             ids=ids,outputs=outputs,events=events,logits=sha256_file(out/'logits.npy'),receipt=RECEIPT_SHA,
             library=sha256_file(library),device=torch.cuda.get_device_name(),torch_peak=torch.cuda.max_memory_allocated()))


if __name__=='__main__':run()
