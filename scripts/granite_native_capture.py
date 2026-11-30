"""Capture full-model MoE boundaries; hold references outside the native demand worker."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from audit_granite_control import read,require
from budget_scope import save
from granite_external_run import INPUTS
from granite_read_floor import REFERENCE
from granite_rtn_cache_run import model_for
from granite_rtn_stream import MANIFEST
from granite_selected_cal import start
from harpq.granite_native import inventory_lines
from harpq.granite_progressive import BF16_INDEX
from harpq.integrity import sha256_file


@torch.inference_mode()
def run(a):
    start(a.core,packed=True);a.cell="frequency4"
    m=read(a.manifest,MANIFEST);index=read(a.index,BF16_INDEX)
    ref=read(a.reference,REFERENCE);require(ref["inputs"]==INPUTS,"incorrect requests")
    model,plans,slots,_,_=model_for(a)
    def bits(t):return t.detach().contiguous().view(torch.uint16).cpu().numpy().copy()
    vals={k:[] for k in ("x","router","up","act","down","mix","gates")};routers=[]
    for l,layer in enumerate(model.model.layers):
        b=layer.block_sparse_moe;w=bits(b.router.layer.weight)
        require(sha256(w).hexdigest()==index["tensors"][f"model.layers.{l}.block_sparse_moe.router.layer.weight"][3][0],"router identity")
        routers.append(w)
        def router(mod,args,o):
            vals["router"].append(bits(o[4].bfloat16()))
            vals["gates"].append(bits(o[2]))
        b.router.register_forward_hook(router)
        def up(mod,args,o):vals["up"].append(bits(o))
        def down(mod,args,o):
            vals["act"].append(bits(args[0]));vals["down"].append(bits(o))
        def mix(mod,args,o):
            vals["x"].append(bits(args[0]).reshape(1024));vals["mix"].append(bits(o[0]).reshape(1024))
        b.input_linear.register_forward_hook(up);b.output_linear.register_forward_hook(down);b.register_forward_hook(mix)
    for q,ids in enumerate(INPUTS):
        slots.clear();past=None
        for j,token in enumerate(ids):
            z=model(input_ids=torch.tensor([[token]],device="cuda"),past_key_values=past,use_cache=True);past=z.past_key_values
            require(sha256(z.logits[0,0].float().cpu().numpy()).hexdigest()==ref["witness"][q]["logits"][j],"capture changed logits")
            require([p.routes[-1][0].tolist() for p in plans]==ref["witness"][q]["ordered"][j],"capture changed routing")
    checks={}
    for name,data in (("inputs.u16",np.stack(vals.pop("x"))),("routers.u16",np.stack(routers))):
        path=a.out/name
        with path.open("xb") as f:data.astype("<u2").tofile(f)
        checks[name]=sha256_file(path)
    with (a.out/"inventory.txt").open("x") as f:
        for line in inventory_lines(m["matrices"]):print(line,file=f)
    with (a.out/"oracle.npz").open("xb") as f:np.savez_compressed(f,**{k:np.stack(v) for k,v in vals.items()})
    for name in ("inventory.txt","oracle.npz"):checks[name]=sha256_file(a.out/name)
    save(a.out/"capture.json",dict(files=checks,reference=REFERENCE,manifest=MANIFEST,ids=INPUTS))
    print(sha256_file(a.out/"capture.json"),checks,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("core","manifest","pack","lib","ranks","index","reference","out"):p.add_argument(key,type=Path)
    run(p.parse_args())
