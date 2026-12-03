"""Thin full-graph replay: 67 permanent weights, 160 ordered direct reads, one GPU workspace."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch as t
from transformers.cache_utils import DynamicCache
from budget_scope import read_bytes
from thin_memory import bounds
from certify_thin_common import GPU, LIMIT, admit, bank, gpu_lock, sha256_file
import score_gguf_control as g
try:
    from harpq.thin_step import verify_step
except ModuleNotFoundError as exc:
    if exc.name!="harpq.thin_step":raise
    from thin_step import verify_step

CONST="263dea4cd6de3995d568ba2ec270068aebc02622c9f92ff14d426011fe503ace"


def sources():
    twin=Path(os.environ["TWIN"])
    allowed={twin/"coupled.pack",twin/"common.pack",Path(os.environ["P"])/"tail.pack"}
    opened=set()
    def guard(event,args):
        if event=="open" and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0]))
            if path.suffix.lower() in (".pack",".gguf",".safetensors"):
                absolute=path.resolve()
                if absolute not in allowed:raise PermissionError("unplanned weight file")
                opened.add(absolute)
    sys.addaudithook(guard)
    return opened,allowed


def graph(e,b):
    ix={n:{"shape":list(v[1])} for n,v in b.spec.items() if not n.endswith(".weight")}
    net,state,order,shared,cfg=g.anchor_skeleton(ix,e)
    class OnDemand:
        def __contains__(self,n):
            return n in ix and b.spec[n][0] in b.rows
        def __getitem__(self,n):
            if e.pending is not None:raise RuntimeError("overwriting an outstanding gate/up pair")
            return b.tensor(n,e.w[0])
    e.common=OnDemand()
    fixed=0
    for n in sorted(shared):
        mod,k=n.rsplit(".",1)
        w=b.tensor(n)
        fixed+=w.nbytes
        setattr(net.get_submodule(mod),k,t.nn.Parameter(w,requires_grad=False))
    assert b.calls==len(shared)==67 and b.paid==182312960 and fixed==1049640960
    net.model.rotary_emb=g.MistralRotaryEmbedding(cfg,device="cuda")
    net.eval()
    return net,state,order


def history(e,b,net,state,order,ids,old,*,verify=verify_step,extras=lambda:{},capture=None,probe=None):
    row=old["row"]
    warm=old["warm"]
    ck=DynamicCache()
    records=[]
    for j in range(9):
        pos=15+j
        x=t.as_tensor((ids[row,:16] if j==0 else ids[row,pos:pos+1]).copy(),device="cuda")[None,:]
        state.names.clear();e.visits.clear();b.names.clear()
        a0,c0=e.counters();p0,n0=b.paid,b.calls
        t.cuda.synchronize()
        io=read_bytes()
        if probe is not None:probe.begin(j)
        start=time.perf_counter_ns()
        if j in (3,7):e.switch(j==3)
        assert e.counters()==(a0,c0) and (b.paid,b.calls)==(p0,n0)
        out=net(input_ids=x,past_key_values=ck,use_cache=True)
        y=out.logits[0,-1].contiguous()
        _=int(y.argmax().item())
        t.cuda.synchronize()
        stop=time.perf_counter_ns()
        ns=stop-start
        guest=read_bytes()-io
        if probe is not None:probe.finish(j,start,stop)
        assert out.past_key_values is ck and e.pending is None and state.names==order
        assert b.names==[n for n in order if n in e.common] and e.visits==list(range(32))
        kv=tuple(ck.key_cache)+tuple(ck.value_cache)
        assert len(kv)==64 and all(v.is_cuda and v.shape==(1,8,pos+1,128) and v.dtype==t.float32 for v in kv)
        digest=sha256()
        for v in kv:digest.update(v.contiguous().cpu().numpy())
        end,c=e.counters()
        scores=y.cpu().numpy()
        if capture is not None:capture(scores)
        r=dict(step=j,ns=ns,guest=guest,common=[b.paid-p0,b.calls-n0],gates=[end-a0,c-c0],
               held=e.held(),reserved=t.cuda.memory_reserved(),kv_bytes=sum(v.nbytes for v in kv),
               hashes=[sha256(scores).hexdigest(),digest.hexdigest()],**extras())
        ref=old["steps"][j][11:13] if "steps" in old else None
        if warm:
            # Unmeasured warming may fault additional executable pages. Preserve the real counter.
            minimum=r["common"][0]+r["gates"][0]
            assert guest>=minimum
            verify(dict(r,guest=minimum),j,ref)
        else:verify(r,j,ref)
        records.append(r)
    return dict(row=row,warm=warm,steps=records)


def run(block,archived):
    cg,idle=admit()
    root=Path(os.environ["F"])/"constant"
    pin=root/"audit.json";old=root/f"{block}.paired.json"
    assert sha256_file(pin)==CONST and sha256_file(old)==json.loads(pin.read_bytes())["receipts"][old.name]
    oldrows=json.loads(old.read_bytes())["rows"]
    inputs=Path(os.environ["I"])
    assert sha256_file(inputs)==g.CAL_INPUT
    ids=np.fromfile(inputs,"<i8").reshape(64,64)
    if archived:
        from one_gpu import Live
        new=lambda:Live("paired")
    else:
        os.environ["TWIN_SOURCE_EQ"]=os.environ["EQ"]
        os.environ["EQ"]=os.environ["TWIN"]
        from clock_twin_live import Live
        new=lambda:Live("paired",first_use=True,ephemeral=True)
    opened,allowed=sources()
    e=new();b=bank();net,state,order=graph(e,b)
    assert not e.held() and e.counters()==(0,0)
    t.cuda.synchronize()
    startup=dict(paid=b.paid,calls=b.calls,allocated=t.cuda.memory_allocated())
    rows=[]
    for oldrow in oldrows:
        rows.append(history(e,b,net,state,order,ids,oldrow))
        print("verified history",oldrow["row"],flush=True)
    assert opened==allowed and not e.held()
    b.close()
    peak=t.cuda.max_memory_reserved()
    assert peak<=LIMIT and int((cg/"memory.events").read_text().split("oom_kill ")[1].split()[0])==0
    return dict(block=block,scope=cg.name,gpu=GPU,idle=idle,limit=LIMIT,inputs=g.CAL_INPUT,old=sha256_file(old),
                opened=sorted(p.name for p in opened),host=int((cg/"memory.peak").read_text()),peak=peak,
                events=(cg/"memory.events").read_text(),envelope=bounds(cg),startup=startup,rows=rows)


if __name__=="__main__":
    import argparse
    if not __debug__:raise RuntimeError("evidence requires assertions")
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("block",type=int,choices=(0,1))
    p.add_argument("--archive-worker",action="store_true");a=p.parse_args()
    with gpu_lock(GPU),t.inference_mode(),t.jit.optimized_execution(False):result=run(a.block,a.archive_worker)
    with open(f"{a.block}.thin.json","x") as f:json.dump(result,f,sort_keys=True)
