"""Greedy histories from sealed prompts and dense publisher-weight quantization."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from audit_granite_control import read,require
from budget_scope import save
from granite_external_run import INPUTS
from granite_past_run import build_model
from granite_selected_cal import GPU,start
from harpq.granite_selected import replay_choices
from harpq.integrity import sha256_file

PROMPTS="c4bef186e7f7648989dbe04e73492fd09665d79414686ac928f6481f2a482fd5"
CONTEXT32="76f45a67fdfb4cce83c68cd7785927107bb7f5039204933bcf7fb34b215eeac6"


@torch.inference_mode()
def run(a):
    start(a.assets);a.arm="dynamic";a.label="A";model,plans=build_model(a)
    pin=CONTEXT32 if a.context32 else PROMPTS
    panel=read(a.prompts,pin);warm=panel["warmups"] if a.context32 else [r[:4] for r in INPUTS]
    width,steps=(16,32) if a.context32 else (4,7)
    prompts=panel["prompts"];witness=[];all_ids=[];scores=[]
    require(len(warm)==2 and len(prompts)==16 and all(len(r)==width for r in warm+prompts),"bad panel")
    boundaries=[]
    if a.boundaries:
        def hook(after):
            def capture(module,args,out):
                x=out if after else args[0]
                boundaries.append(x.detach().contiguous().view(torch.uint16).cpu().numpy().reshape(1024).copy())
            return capture
        for layer in model.model.layers:
            for mod in (layer.input_layernorm,layer.self_attn.o_proj,layer.post_attention_layernorm):
                for after in (False,True):mod.register_forward_hook(hook(after))
    for prompt in warm+prompts:
        ids=list(prompt);kv=None;hashes=[];ordered=[]
        for j in range(steps):
            z=model(input_ids=torch.tensor([[ids[j]]],device="cuda"),past_key_values=kv,use_cache=True)
            kv=z.past_key_values;s=z.logits[0,0].float().cpu().numpy().copy()
            require(s.shape==(49152,) and np.isfinite(s).all(),"invalid logits")
            if width-1<=j<steps-1:ids.append(int(s.argmax()))
            scores.append(s);hashes.append(sha256(s).hexdigest())
            ordered.append([p.routes[-1][0].tolist() for p in plans])
        all_ids.append(ids);witness.append(dict(logits=hashes,ordered=ordered))
    if not a.context32:require(all_ids[:2]==INPUTS,"original greedy histories changed")
    masks=np.stack([[np.concatenate(v) for v in p.applied] for p in plans],-1)
    replay_choices(np.stack([np.concatenate(p.routes) for p in plans],1),
                   masks,"dynamic",np.zeros((24,32),int))
    f=a.out/"scores.f32"
    with f.open("xb") as stream:np.stack(scores).astype("<f4").tofile(stream)
    for wave in range(2):
        selected=all_ids[2+wave*8:10+wave*8]
        for reverse in (False,True):
            rows=all_ids[:2]+(selected[::-1] if reverse else selected)
            with (a.out/f"ids-{wave}-{int(reverse)}.txt").open("x") as stream:
                for row in rows:print(*row,file=stream)
    extra={}
    if a.context32:
        m=a.out/"applied.u8"
        with m.open("xb") as stream:masks.astype("u1").tofile(stream)
        extra=dict(positions=steps,applied=sha256_file(m))
    save(a.out/"oracle.json",dict(gpu=GPU,prompts=pin,policy="dynamic",inputs=all_ids,
                                 scores=sha256_file(f),witness=witness,**extra))
    print(sha256_file(a.out/"oracle.json"),flush=True)
    if a.boundaries:
        with (a.out/"boundary.bin").open("xb") as f:np.stack(boundaries).reshape(18,steps,24,6,1024).tofile(f)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","fit","prompts","out"):p.add_argument(k,type=Path)
    p.add_argument("--boundaries",action="store_true")
    p.add_argument("--context32",action="store_true")
    run(p.parse_args())
