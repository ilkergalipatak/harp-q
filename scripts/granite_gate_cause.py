"""Isolate one gate normalization on the captured real MoE input, holding all expert outputs fixed."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from audit_marian_bands import read,require
from granite_past_run import build_model
from granite_selected_cal import start
from harpq.integrity import sha256_file

PIN="9c944b8ecca392d801622a53ca73fcf893935ff2e6c11f5458ec74f211ea0761"


@torch.inference_mode()
def run(d):
    diag=d/"boundary-v2";receipt=read(diag/"result.json",PIN)
    a,b=(np.memmap(path,dtype="<u2",mode="r").reshape(2,64,24,6,1024)
         for path in (diag/"boundary.bin",diag/"tight/pilot/boundary.bin"))
    for name,key in (("boundary.bin","dense"),("tight/pilot/boundary.bin","native"),("router.bin","router")):
        require(sha256_file(diag/name)==receipt[key],"changed boundary")
    pr=d.parent.parent.parent;assets=pr.parent/"assets";start(assets)
    model,_=build_model(SimpleNamespace(assets=assets,arm="dynamic",label="A",fit=pr/"rtn-mixed-v1/w6-B/result.json"))
    l=5;t=55;i=1;layer=model.model.layers[l];mod=layer.block_sparse_moe
    require(np.array_equal(a[i,t,l],b[i,t,l]) and np.array_equal(a[:i],b[:i]),"not the first affected MoE")
    def gpu(x):return torch.from_numpy(x.copy()).cuda().view(torch.bfloat16)
    def bits(x):return x.contiguous().view(torch.uint16).cpu().numpy()
    snap={}
    def router(_,args,out):
        snap.update(order=out[0],batch=out[1],gates=out[2],z=out[4])
    def outputs(_,args,out):snap.update(down=out)
    mod.router.register_forward_hook(router);mod.output_linear.register_forward_hook(outputs)
    residual=gpu(a[i,t,l,4]);mix,_=mod(gpu(a[i,t,l,5]).reshape(1,1,1024))
    z=snap["z"];v,ids=z.topk(8,dim=-1);exp=(v-v[:,:1]).exp();serial=torch.zeros_like(exp[:,:1])
    for j in range(8):serial=serial+exp[:,j:j+1]
    tree=exp
    for k in (4,2,1):tree=tree+tree[:,torch.arange(8,device="cuda")^k]
    words=np.fromfile(diag/"router.bin","<u2").reshape(2,64,24,32)
    require(np.array_equal(bits(z.bfloat16()).ravel(),words[i,t,l]),"different raw router logits")
    weight=v.softmax(-1).bfloat16();linear=(exp/serial).bfloat16();paired=(exp/tree).bfloat16()
    require(torch.equal(weight.flatten()[snap["order"]],snap["gates"]),"gate identity")
    want=a[i,t,l+1,0];native=b[i,t,l+1,0]
    def successor(m):return bits(residual + m.reshape(1024)*layer.residual_multiplier)
    require(np.array_equal(successor(mix),want),"unmodified block does not reproduce oracle")
    results={}
    for name,gates in (("vendor",weight),("serial",linear),("tree",paired)):
        down=snap["down"]*gates.flatten()[snap["order"]][:,None]
        out=torch.zeros((1,1024),device="cuda",dtype=down.dtype).index_add(0,snap["batch"],down)
        after=successor(out);results[name]=dict(vs_reference=int((after!=want).sum()),vs_native=int((after!=native).sum()),
                                               gate_words=bits(gates).ravel().tolist())
    return dict(router_ids=ids.tolist()[0],logits=v.tolist()[0],results=results,upstream_equal=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path)
    print(json.dumps(run(p.parse_args().study),sort_keys=True,allow_nan=False))
