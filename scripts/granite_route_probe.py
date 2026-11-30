"""Nondeployable causal interventions in the full Granite model, training split only."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F

from audit_granite_control import require,read
from budget_scope import cgroup
from granite_bf16_control import GPU
from granite_interval_dev import DEV
from granite_progressive_run import create
from harpq.granite_progressive import dense_weight
from harpq.granite_route_probe import summarize
from harpq.integrity import sha256_file
from harpq.marian_assets import verify_asset
from harpq.publication_assets import GRANITE
from prepare_marian_bands import save

PINS={"bf16":"9b2444626f27f86ab1a317103ebf1d353ab53cfb0d8594487ed7ab5ca0c9f376",
      "native":"cc8bf247cdeee71127e3e45b88661d8b2b9e01b694863eacc1cf7a7b487e1898"}


def dispatch(keys, coefficients, dtype):
    ids=keys.topk(8,dim=1).indices
    gates=coefficients.gather(1,ids).softmax(1).to(dtype)
    order=ids.flatten().sort().indices
    return (order,order//8,gates.flatten()[order],torch.bincount(ids.flatten(),minlength=32).tolist())


@torch.inference_mode()
def run(a):
    cgroup(6);torch.set_num_threads(2)
    require(os.environ.get("CUDA_VISIBLE_DEVICES")==GPU and torch.cuda.device_count()==1
            and torch.cuda.get_device_name(0)=="NVIDIA GeForce RTX 4090","physical GPU 0")
    for name,spec in GRANITE[2].items():
        verify_asset(a.assets/name,*spec)
    ids=np.asarray(read(a.panel,DEV)["rows"],dtype="i8")
    require(ids.shape==(64,65),"wrong training panel")
    model=create(SimpleNamespace(backend="dense",assets=a.assets),0)
    losses={}; calls={};same_sets={}
    ref=np.empty((64,24,64,32),dtype="f4")
    paths={"bf16":a.bf16,"native":a.w6}
    for arm in ("bf16","native","sets","gates","both"):
        if arm=="native":
            for layer in model.model.layers:
                for part in ("input_linear","output_linear"):
                    w=getattr(layer.block_sparse_moe,part).weight
                    for e in range(32):
                        w[e].copy_(torch.from_numpy(dense_weight(w[e].float().cpu().numpy(),3)))
        loss=[];pred=[];hooks=[];count=matches=0
        for i,layer in enumerate(model.model.layers):
            def hook(m,args,out,i=i):
                nonlocal count,matches
                now=out[4]
                require(now.shape==(64,32) and torch.isfinite(now).all(),"router dimensions or amplitude")
                count+=len(now)
                if arm=="bf16":
                    ref[j,i]=now.cpu().numpy()
                    return
                other=oracle[i]
                keys=other if arm in ("sets","both") else now
                coeff=other if arm in ("gates","both") else now
                dispatch_out=dispatch(keys,coeff,args[0].dtype)
                if arm=="native":
                    require(all(torch.equal(x,y) for x,y in zip(dispatch_out[:3],out[:3],strict=True))
                            and dispatch_out[3]==out[3],"self/self differs from actual router")
                matches+=int((keys.topk(8,1).indices.sort(1).values==
                              other.topk(8,1).indices.sort(1).values).all(1).sum())
                return (*dispatch_out,now)
            hooks.append(layer.block_sparse_moe.router.register_forward_hook(hook))
        for j,row in enumerate(ids):
            t=torch.from_numpy(row).cuda()
            oracle=torch.from_numpy(ref[j]).cuda() if arm!="bf16" else None
            logits=model(input_ids=t[:-1][None],use_cache=False).logits[0].double()
            loss.append(F.cross_entropy(logits,t[1:],reduction="none").cpu().numpy())
            pred.append(logits.argmax(1).cpu().numpy())
        for h in hooks:h.remove()
        losses[arm]=np.stack(loss)
        if arm in paths:
            require(sha256_file(paths[arm])==PINS[arm],"wrong development controls")
            with np.load(paths[arm],allow_pickle=False) as old:
                require(np.array_equal(pred,old["pred"]) and np.array_equal(losses[arm],old["loss"]),
                        "baseline does not reproduce measured development scores")
        require(count==64*64*24 and (arm not in ("sets","both") or matches==count),"incomplete intervention")
        calls[arm]=count;same_sets[arm]=matches if arm!="bf16" else count
        print(arm,count,float(losses[arm].mean()),flush=True)
    path=a.out/"loss.npz"
    with path.open("xb") as f:np.savez(f,**losses)
    save(a.out/"result.json",dict(panel=DEV,controls=PINS,gpu=GPU,loss=sha256_file(path),
                                  positions=calls,same_sets=same_sets,report=summarize(losses)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","panel","bf16","w6","out"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
