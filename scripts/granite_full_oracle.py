"""One-way diagnostics outside the native group: require pre-existing full score and route seals."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from audit_granite_control import read,require
from granite_external_run import INPUTS
from granite_read_floor import REFERENCE
from granite_rtn_cache_run import model_for
from granite_selected_cal import start


@torch.inference_mode()
def run(a):
    start(a.core,packed=True);a.cell="frequency4";ref=read(a.reference,REFERENCE)
    model,plans,slots,_,_=model_for(a)
    vals={k:[] for k in ("h","norm","ctx","att","post","moe","final","scores")}
    def hook(k,j):
        def collect(module,args,out):
            t=args[0] if j==0 else out
            vals[k].append(t.detach().contiguous().view(torch.uint16).cpu().numpy().reshape(-1).copy())
        return collect
    for layer in model.model.layers:
        for mod,keys in ((layer.input_layernorm,("h","norm")),(layer.self_attn.o_proj,("ctx","att")),
                         (layer.post_attention_layernorm,("post","moe"))):
            for j,k in enumerate(keys):mod.register_forward_hook(hook(k,j))
    model.lm_head.register_forward_hook(hook("final",0))
    for q,ids in enumerate(INPUTS):
        slots.clear();past=None
        for j,token in enumerate(ids):
            z=model(input_ids=torch.tensor([[token]],device="cuda"),past_key_values=past,use_cache=True);past=z.past_key_values
            scores=z.logits[0,0].float().cpu().numpy().copy()
            require(sha256(scores).hexdigest()==ref["witness"][q]["logits"][j] and
                    [p.routes[-1][0].tolist() for p in plans]==ref["witness"][q]["ordered"][j],"oracle changed")
            vals["scores"].append(scores)
    with a.out.open("xb") as f:np.savez(f,**{k:np.stack(v) for k,v in vals.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("core","manifest","pack","lib","ranks","reference","out"):p.add_argument(key,type=Path)
    run(p.parse_args())
