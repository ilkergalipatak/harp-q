"""Two fixed real requests; publisher-weight oracle, never mounted in the native worker."""
import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from audit_granite_control import read,require
from budget_scope import save
from granite_past_run import build_model
from granite_selected_cal import start
from granite_workload_oracle import CONTEXT32
from harpq.granite_selected import replay_choices
from harpq.granite_full64_ahead import cohort

OLD="ef78ce309ea9776cfd54170c2ac09cdeb65d88cebdaa6033a46825f35b5fc336"


@torch.inference_mode()
def oracle(ctx,d,*,extended=False):
    pr=ctx.parent.parent;assets=pr.parent/"assets"
    start(assets);model,plans=build_model(SimpleNamespace(assets=assets,arm="dynamic",label="A",fit=pr/"rtn-mixed-v1/w6-B/result.json"))
    prior=read(ctx/"oracle/oracle.json",OLD)
    indices,prompts=cohort(read(ctx/"input/prompts.json",CONTEXT32),extended)
    observations=[]
    for i,prompt in enumerate(prompts):
        ids=list(prompt);kv=None;hashes=[];routes=[];argmax=[]
        for pos in range(64):
            z=model(input_ids=torch.tensor([[ids[pos]]],device="cuda"),past_key_values=kv,use_cache=True)
            kv=z.past_key_values;s=z.logits[0,0].float().cpu().numpy()
            require(len(kv)==24 and all(k.is_cuda and v.is_cuda and k.shape[-2]==v.shape[-2]==pos+1
                    for k,v in kv),"not a live device KV cache")
            require(s.shape==(49152,) and np.isfinite(s).all(),"invalid scores")
            hashes.append(sha256(s.astype("<f4",copy=False)).hexdigest());argmax.append(int(s.argmax()))
            routes.append([p.routes[-1][0].tolist() for p in plans])
            if 15<=pos<63:ids.append(argmax[-1])
        old=prior["witness"][indices[i]]
        require(ids[:32]==prior["inputs"][indices[i]] and hashes[:32]==old["logits"] and routes[:32]==old["ordered"],
                "old full model prefix changed")
        observations.append(dict(ids=ids,logits=hashes,ordered=routes,argmax=argmax))
    masks=np.stack([[np.concatenate(v) for v in p.applied] for p in plans],-1)
    replay_choices(np.asarray([q["ordered"] for q in observations]).reshape(-1,24,8),masks,"dynamic",np.zeros((24,32),int))
    raw="".join(" ".join(map(str,row))+"\n" for row in prompts).encode()
    with (d/"prompts.txt").open("xb") as f:f.write(raw)
    save(d/"oracle.json",dict(old=OLD,panel=CONTEXT32,prompts=prompts,policy="dynamic",rows=observations,
                              masks=sha256(masks.astype("u1").tobytes()).hexdigest()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("ctx",type=Path);p.add_argument("study",type=Path)
    roster=p.add_mutually_exclusive_group()
    roster.add_argument("--extended",action="store_true");roster.add_argument("--confirmation",action="store_true")
    a=p.parse_args();oracle(a.ctx,a.study,extended="confirmation" if a.confirmation else a.extended)
