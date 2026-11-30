"""Localize a failed Granite trace replay without scoring any intervention."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from budget_scope import cgroup
from audit_granite_control import read
from granite_interval_dev import DEV
from granite_progressive_run import create
from harpq.granite_route_probe import PINS
from harpq.integrity import sha256_file


@torch.inference_mode()
def run(a):
    cgroup(6);torch.set_num_threads(2)
    if sha256_file(a.baseline)!=PINS["bf16"]:
        raise ValueError("wrong baseline")
    ids=read(a.panel,DEV)["rows"]
    model=create(SimpleNamespace(backend="dense",assets=a.assets),0)
    with np.load(a.baseline,allow_pickle=False) as z:
        old,top=z["loss"][:8],z["pred"][:8]
    first=None;previous=None
    class StableAdd(TorchDispatchMode):
        calls=0
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            stable=func==torch.ops.aten.index_add.default
            if stable:
                self.calls+=1
                torch.use_deterministic_algorithms(True)
            try:return func(*args,**(kwargs or {}))
            finally:
                if stable:torch.use_deterministic_algorithms(False)
    from contextlib import nullcontext
    for meta,hooked,det in [(True,False,False),(True,False,False),(False,False,False),
                             (True,True,False),(False,True,False),(True,True,True),(True,True,True),
                             (True,True,"add"),(True,True,"add")]:
        torch.use_deterministic_algorithms(det is True)
        mode=StableAdd() if det=="add" else nullcontext()
        hooks=[]
        if hooked:
            def observe(m,args,o):
                assert torch.isfinite(o[4]).all()
                o[4].cpu().numpy()
            hooks=[l.block_sparse_moe.router.register_forward_hook(observe) for l in model.model.layers]
        loss=[];pred=[]
        for row in ids[:8]:
            t=torch.tensor(row,device="cuda")
            with mode:
                x=model(input_ids=t[:-1][None],use_cache=False,output_router_logits=meta).logits[0].double()
            loss.append(F.cross_entropy(x,t[1:],reduction="none").cpu().numpy())
            pred.append(x.argmax(1).cpu().numpy())
        for h in hooks:h.remove()
        x=np.stack(loss)
        if first is None:first=x
        print("router-metadata hook deterministic",meta,hooked,det,"/512 pred mismatch",
              int((pred!=top).sum()),"loss mismatch",int((x!=old).sum()),
              "max vs old",float(abs(x-old).max()),"max vs first",float(abs(x-first).max()),
              "exact previous",previous is not None and np.array_equal(previous,x),
              "index_add calls",getattr(mode,"calls",0),flush=True)
        previous=x.copy()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","panel","baseline"):p.add_argument(k,type=Path)
    run(p.parse_args())
