"""Stream full Mistral with per-input up pages and a train-only fixed down allocation."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import silu
from harpq import mixtral_wsl as wsl
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS,names
from harpq.qlang import depth,layout,PINS as PRIOR
from harpq.qswap import PINS,MAP,ARMS,bill,choose_layers
from qgroup_study import CRC,MANIFEST,GPU,write
from qlang_model import Engine,attach_model,score_windows

OLD="8bd06b43b1be2dd08f53c52c9b812924baab7d18e3fefbccd30b2d84454788cf"


class Trade(Engine):
    def plan(self,static,pages,layers,lanes=()):
        self.reset();self.static=static;self.pages=pages;self.layers=set(layers);self.lanes=lanes

    def requested_depth(self,n):
        return 4 if n.endswith(".down_proj") and int(n.split(".")[2]) in self.layers else depth(n,"full")

    def linear(self,n,x,arm):
        i=int(n.split(".")[2])
        if n.endswith(".up_proj"):
            if self.gate is None or self.gate[0]!=i:raise ValueError("wrong gate")
            g=self.gate[1];self.gate=None
            mask=self.select(i,g,"static" if self.static else "dynamic",self.pages)
            y=self.apply(n,x,(2,3))
            return torch.where(mask,y[3],y[2])
        if self.gate is not None:raise ValueError("stale gate")
        if self.lanes and n.endswith(".down_proj") and i in self.layers:
            y=self.apply(n,x,(3,4))
            for lane,target in enumerate(self.lanes):
                if target==i:
                    sl=slice(32*lane,32*(lane+1));y[3][sl].copy_(y[4][sl])
            return y[3]
        d=self.requested_depth(n);y=self.apply(n,x,(d,))[d]
        if n.endswith(".gate_proj"):self.gate=(i,silu(y))
        return y


@torch.inference_mode()
def run(a):
    idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    train=a.job in ("probe","screen20")
    pin=PRIOR["wiki"] if a.job=="replay" else PINS["fit" if train else a.job]
    ids=np.load(BytesIO(bound_bytes(a.panel,pin,65536)),allow_pickle=False)
    if ids.shape!=(32 if train else 64,65) or ids.dtype!=np.int64 or sha256_file(a.crc)!=CRC:
        raise ValueError("input identity or geometry")
    meta=json.loads(bound_bytes(a.packs/"manifest.json",MANIFEST,1<<20));index=meta["matrices"]
    if meta["format"]!="HQRA0001" or set(index)!=names(True)[0] or meta["shards"]!={k:list(v) for k,v in SHARDS.items()}:
        raise ValueError("manifest binding")
    e=Trade(a.packs,index,native_checksum(a.crc))
    with np.load(BytesIO(bound_bytes(a.maps,MAP,2<<20)),allow_pickle=False) as z:
        ps,ss=z["p"],z["s"]
    if ps.shape!=(32,14336) or ss.shape!=(32,924):raise ValueError("map geometry")
    for p,s in zip(ps,ss):layout(p,s,14336,924)
    e.maps=dict(enumerate(zip(ps,ss)))
    net,state,order,_,_=attach_model(a.model,index,e)
    result=dict(job=a.job,panel=pin,map=MAP,manifest=MANIFEST,gpu=GPU,idle=idle,arms={})

    def forward(label,static,pages,layers,lanes=()):
        table=np.tile(ids,(len(lanes),1)) if lanes else ids
        e.plan(static,pages,layers,lanes);state.prefix=label;state.names.clear()
        y=net(input_ids=torch.from_numpy(table[:,:64].copy()).cuda(),use_cache=False)
        total=sum(sum(index[n]["size"][:e.requested_depth(n)]) for n in order)
        if (state.names!=order or e.gate is not None or set(e.selections)!=set(range(32)) or e.read!=total or
            any(v["pages"]!=len(table)*64*pages for v in e.selections.values()) or
            tuple(y.logits.shape)!=(len(table),64,32000) or y.past_key_values is not None):raise ValueError("graph or billing")
        w=score_windows(y.logits,table)
        print("completed",label,flush=True)
        return dict(windows=w,read=e.read,calls=len(order),selections=e.selections)

    if a.job=="screen20":
        from qswap_wire import PROBE
        from budget_scope import cgroup
        cg=cgroup(4)
        fit=json.loads(bound_bytes(a.fit,PROBE,1<<20))
        four=choose_layers(fit["control"],fit["probes"]);eight=choose_layers(fit["control"],fit["probes"],count=8)
        if (fit["panel"]!=pin or four!=fit["layers"] or four!=[1,24,29,30] or
                eight!=[1,4,5,16,23,24,29,30]):raise ValueError("training receipt changed")
        for arm,k,layers,static in (("original",472,four,False),("few4",20,four,False),
                                    ("few8",20,eight,False),("fixed8",20,eight,True)):
            rec=forward(arm,static,k,layers);rec.update(pages=k,layers=layers,logical=bill(k,len(layers)))
            result["arms"][arm]=rec
        result.update(fit=PROBE,host_cap=int((cg/"memory.max").read_text()),swap_cap=int((cg/"memory.swap.max").read_text()))
    elif a.job=="probe":
        evidence=[]
        for j in range(-1,8):
            lanes=[-1]*4 if j<0 else list(range(j*4,j*4+4))
            rec=forward("train"+str(j),False,472,[i for i in lanes if i>=0],lanes)
            w=np.array(rec.pop("windows")).reshape(4,32)
            if j<0:
                if not np.array_equal(w,np.broadcast_to(w[0],w.shape)):raise ValueError("identical controls differ")
                base=w[0].tolist();probes=[]
            else:probes.extend(w.tolist())
            evidence.append(dict(lanes=lanes,**rec))
        result.update(control=base,probes=probes,layers=choose_layers(base,probes),batches=evidence)
    else:
        chosen=[]
        if a.job=="replay":
            old=json.loads(bound_bytes(a.ref,OLD,1<<20))
            modes=("old","old_static")
        else:
            h=sha256_file(a.fit);fit=json.loads(bound_bytes(a.fit,h,1<<20))
            if (fit["job"],fit["panel"],fit["map"],fit["manifest"])!=("probe",PINS["fit"],MAP,MANIFEST):
                raise ValueError("unexpected training receipt")
            chosen=choose_layers(fit["control"],fit["probes"])
            if chosen!=fit["layers"]:raise ValueError("wrong train-only choice")
            result.update(fit=h,layers=chosen)
            modes=ARMS if a.job=="wiki" else ARMS[::-1]
        for arm in modes:
            swap=arm in ("swap","static_swap");k=472 if swap else 924;layers=chosen if swap else []
            rec=forward(arm,"static" in arm,k,layers)
            rec.update(pages=k,layers=layers,logical=bill(k,len(layers)))
            if rec["logical"]!=121110528:raise ValueError("unmatched budget")
            if a.job=="replay":
                ref=old["arms"]["static" if arm=="old_static" else "dynamic"]
                if rec["windows"]!=ref["windows"] or rec["read"]!=ref["actual_file_bytes"] or {
                        str(i):v for i,v in rec["selections"].items()}!=ref["selections"]:raise ValueError("control replay")
            result["arms"][arm]=rec
    write(a.out/"result.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("job",choices=("probe","replay","wiki","play","screen20"))
    for k in ("panel","model","packs","crc","maps","fit","ref","out"):p.add_argument(k,type=Path)
    with wsl.gpu_lock(GPU):run(p.parse_args())
