"""Frozen 256-segment WMT teacher-forcing controls. No selection fits, no free-run claim."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import MarianConfig, MarianMTModel
from audit_marian_bands import SEAL
from budget_scope import cgroup
from harpq.integrity import sha256_file
from run_marian_bands import GPU, checked
from prepare_marian_bands import save

PANEL="b52fec53912fe62679f35e9f5db55cfa3aaf20a28edd33cf948ebb2830630842"
CAL="775c134486fbefe3afadb47412984fdb7f83ee614613eccb774c0f8b56d6bd1c"
ARMS=("fp32","w4","full","static","dynamic")


class DenseBand(nn.Module):
    def __init__(self,arm,i,oracle,seal,fixed,bias):
        super().__init__()
        def load(tag):
            name=f"{tag}-{i}.npy"
            return torch.from_numpy(np.load(checked(oracle/name,seal["oracle"][name]),allow_pickle=False)).cuda()
        self.register_buffer("base",load("original" if arm=="fp32" else "w6" if arm=="full" else "w4"))
        if arm in ("static","dynamic"):
            self.register_buffer("high",load("w6"))
        self.arm,self.fixed,self.bias=arm,fixed,bias

    def forward(self,x):
        if self.arm not in ("static","dynamic"):
            return F.linear(x,self.base,self.bias)
        z=x.reshape(-1,2048)
        choices=z.reshape(-1,8,256).double().square().sum(2).argmax(1) if self.arm=="dynamic" else (
            torch.full((len(z),),self.fixed,device=z.device))
        y=z.new_empty((len(z),512))
        for b in choices.unique().tolist():
            mask=choices==b
            w=self.base.clone();sl=slice(b*256,(b+1)*256);w[:,sl]=self.high[:,sl]
            y[mask]=F.linear(z[mask],w,self.bias)
        return y.view(*x.shape[:-1],512)


@torch.inference_mode()
def run(a,projection=DenseBand):
    cgroup(4)
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=GPU or torch.cuda.device_count()!=1:
        raise RuntimeError("GPU 0 required")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    rows=json.loads(checked(a.panel,PANEL).read_bytes())["rows"]
    seal=json.loads(checked(a.core/"seal.json",SEAL).read_bytes())
    fixed=json.loads(checked(a.cal,CAL).read_bytes())["fixed"]
    if fixed!=[0,4,0,3,5,3] or len(rows)!=256 or sum(len(x["tgt"]) for x in rows)!=18215:
        raise ValueError("incorrect panel or policy")
    cfg=MarianConfig.from_json_file(checked(a.core/"config.json",seal["config"]))
    model=MarianMTModel(cfg).eval()
    state=torch.load(checked(a.core/"shared.pt",seal["shared"]),weights_only=True,map_location="cpu")
    missing,extra=model.load_state_dict(state,strict=False)
    if set(missing)!={f"model.decoder.layers.{i}.fc2.weight" for i in range(6)} or extra:
        raise ValueError("incorrect common weights")
    del state
    model.cuda()
    for i,layer in enumerate(model.model.decoder.layers):
        layer.fc2=projection(a.arm,i,a.oracle,seal,fixed[i],layer.fc2.bias)
    scores=[]
    for row in rows:
        src=torch.tensor([row["src"]],device="cuda")
        targets=torch.tensor(row["tgt"],device="cuda")
        prev=torch.tensor([[cfg.decoder_start_token_id,*row["tgt"][:-1]]],device="cuda")
        logits=model(input_ids=src, decoder_input_ids=prev,use_cache=False).logits[0]
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite WMT logits")
        nll=F.cross_entropy(logits.double(),targets,reduction="none").cpu().tolist()
        scores.append(dict(id=row["id"],loss=nll,top1=logits.argmax(1).tolist()))
    result=dict(arm=a.arm,device=GPU,panel=PANEL,core=SEAL,cal=CAL,rows=scores,free_generation=False,
                streamed=False,mode="dense causal teacher forcing")
    save(a.out,result);print(a.arm,len(scores),sum(sum(r["loss"]) for r in scores)/18215,sha256_file(a.out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("arm",choices=ARMS)
    for k in ("panel","core","cal","oracle","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
