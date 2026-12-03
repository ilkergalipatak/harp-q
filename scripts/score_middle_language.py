"""Actual 32-layer Mistral on the first 24 positions of each existing A history."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch as t
import score_gguf_control as g
from middle_language import spans, table
from screen_middle_purchase import (CENSUS,GPU,Source,calibration,cgroup,check_idle,digest,expand,
    gpu_lock,pinned,verify_cuda_mask,write_array,write_json)

PLAN="74dd715a90b38d03c70cf2e288520ab240a900fb59e05438b8e39465ad67b54c"
PRIOR="235577f0d4b7891ad7467cf3966201a01f01c07e8856ccd821682d88c91d943f"


def old_losses():
    f=Path(os.environ["TWIN"])/"first-use.OqpVyS/language/0.paired.json"
    old=json.loads(pinned(f,PRIOR))["rows"]
    assert [s["row"] for s in old]==list(range(0,64,8))
    return np.concatenate([np.asarray([j[1] for j in r["steps"]]).T for r in old])


class Engine:
    def linear(self,name,x,arm):
        w=self.active[name]
        if not isinstance(w,tuple):return t.nn.functional.linear(x,w)
        assert x.shape==(64,24,4096)
        return t.cat([t.nn.functional.linear(x[:,a:b],w[int(high)])
                      for a,b,high in spans()],dim=1)


def pair(i,source,cent,flag,mask):
    # All groups reach the high endpoint somewhere in this 24-position
    # quality replay; the union of the two representations is charged here.
    pair=t.empty((2,2,14336,4096),device="cuda",dtype=t.float32)
    mu=t.from_numpy(cent[i].copy()).cuda();fl=t.from_numpy(flag[i]).cuda()
    for j in range(14):
        k=14*i+j;p=source.get(k,0);m=source.get(k,1)
        hi=(expand(p,mu,fl,m) if i%2 else expand(p,mu,fl,m,source.get(k,2)))
        lo=hi if mask[i,j] else expand(p,mu,fl,None if i%2 else m)
        for level,w in enumerate((lo,hi)):
            pair[level,:,1024*j:1024*(j+1)].copy_(w.reshape(8,2,128,4096).transpose(0,1).reshape(2,1024,4096))
    return pair


def run(arm):
    mask=table(arm,json.loads(pinned(Path("budget.json"),PLAN)))
    rows=json.loads(pinned(Path("../census.json"),CENSUS))["records"]
    cg=cgroup(4);idle=check_idle(GPU);verify_cuda_mask(GPU)
    assert g.GPU==GPU
    t.cuda.set_per_process_memory_fraction((8<<30)/t.cuda.get_device_properties(0).total_memory)
    t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
    ids=np.frombuffer(pinned(Path(os.environ["I"]),g.CAL_INPUT),"<i8").reshape(64,64)
    cent,fl=calibration(Path(os.environ["P"]));source=Source(rows,True)
    bank=g.Weights(Path(os.environ["G"]),Path(os.environ["L"]))
    engine=Engine();net,state,order,shared,cfg=g.anchor_skeleton(
        {n:{"shape":list(v[1])} for n,v in bank.spec.items() if not n.endswith(".weight")},engine)
    for n in sorted(shared):
        parent,key=n.rsplit(".",1)
        setattr(net.get_submodule(parent),key,t.nn.Parameter(bank.tensor(n),requires_grad=False))
    net.model.rotary_emb=g.MistralRotaryEmbedding(cfg,device="cuda");net.eval()
    layers=list(net.model.layers);norm=net.model.norm;net.model.norm=t.nn.Identity();net.model.config.num_hidden_layers=1
    hidden=net.model.embed_tokens(t.from_numpy(ids[:,:24].copy()).cuda());visits=[]
    try:
        for i,layer in enumerate(layers):
            family=order[7*i:7*i+7];engine.active={};w=pair(i,source,cent,fl,mask)
            for n in family:
                if n.endswith(("mlp.gate_proj","mlp.up_proj")):
                    r=int(n.endswith("up_proj"));engine.active[n]=(w[0,r],w[1,r])
                else:engine.active[n]=bank.tensor(n)
            net.model.layers=t.nn.ModuleList([layer]);layer.self_attn.layer_idx=0;state.names.clear()
            out=net.model(inputs_embeds=hidden,use_cache=False)
            assert state.names==family and out.past_key_values is None
            hidden=out.last_hidden_state;visits.extend(family);del engine.active,w
            print("verified layer",i,flush=True)
    finally:source.close()
    assert len(layers)==32 and visits==order and len(bank.audit)==227
    losses=[]
    for i in range(0,64,2):
        y=net.lm_head(norm(hidden[i:i+2,15:24])).double()
        labels=t.from_numpy(ids[i:i+2,16:25].copy()).cuda()
        losses.append((t.logsumexp(y,dim=-1)-y.gather(2,labels[:,:,None]).squeeze(2)).cpu().numpy())
    loss=np.concatenate(losses);assert loss.shape==(64,9) and np.isfinite(loss).all() and loss.min()>=0
    old_error=float(abs(loss-old_losses()).max()) if arm=="prior" else None
    if arm=="prior": assert old_error<.004,old_error
    stages=[sum(s==j for _,s,_ in source.log) for j in range(3)]
    assert stages==[448,448,224]
    path=Path(f"language-{arm}.npy");write_array(path,loss)
    write_json(f"language-{arm}.json",dict(gpu=GPU,idle=idle,scope=cg.name,input=g.CAL_INPUT,plan=PLAN,
        old_max_abs=old_error,arm=arm,groups=int(mask.sum()),layers=len(layers),targets=loss.size,
        common=len(bank.audit),source_stages=stages,sha=digest(path),ppl=float(np.exp(loss.mean())),
        host_peak=int((cg/"memory.peak").read_text()),gpu_peak=t.cuda.max_memory_allocated(),
        events=(cg/"memory.events").read_text(),gguf=g.GG,native_lib=g.LIB))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require assertions")
    with gpu_lock(GPU),t.inference_mode():run(sys.argv[1])
