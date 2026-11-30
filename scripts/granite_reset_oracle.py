"""Seal full-vocabulary reset-only predictions without access to the expert pack."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from budget_scope import save
from granite_external_run import INPUTS
from granite_past_run import build_model
from granite_selected_cal import GPU,start
from harpq.granite_reset import verify_resets
from harpq.integrity import sha256_file


@torch.inference_mode()
def run(a):
    start(a.assets);a.arm="reset";model,plans=build_model(a)
    witness=[];boundaries=[]
    if a.boundaries:
        def capture(after):
            def hook(module,args,value):
                x=value if after else args[0]
                boundaries.append(x.detach().contiguous().view(torch.uint16).cpu().numpy().reshape(1024).copy())
            return hook
        for layer in model.model.layers:
            for mod in (layer.input_layernorm,layer.self_attn.o_proj,layer.post_attention_layernorm):
                for after in (False,True):mod.register_forward_hook(capture(after))
    for history in INPUTS:
        kv=None;logits=[];ordered=[]
        for token in history:
            z=model(input_ids=torch.tensor([[token]],device="cuda"),past_key_values=kv,use_cache=True)
            kv=z.past_key_values;s=z.logits[0,0].float().cpu().numpy()
            if s.shape!=(49152,) or not np.isfinite(s).all():raise ValueError("invalid logits")
            logits.append(sha256(s).hexdigest())
            ordered.append([p.routes[-1][0].tolist() for p in plans])
        witness.append(dict(logits=logits,ordered=ordered))
    verify_resets(np.stack([np.concatenate(p.routes) for p in plans],1),
                  np.stack([[np.concatenate(v) for v in p.applied] for p in plans],-1),2,7)
    save(a.out,dict(policy="reset",gpu=GPU,inputs=INPUTS,witness=witness));print(sha256_file(a.out),flush=True)
    if a.boundaries:
        with a.boundaries.open("xb") as f:np.stack(boundaries).reshape(14,24,6,1024).tofile(f)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("assets","out"):p.add_argument(key,type=Path)
    p.add_argument("--boundaries",type=Path)
    run(p.parse_args())
