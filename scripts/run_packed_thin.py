"""Matched HARP run with packed vocabulary and a charged, first-use 1 GiB projection cache."""
import json
import os
from pathlib import Path
import numpy as np
import torch as t
from certify_thin_common import GPU,LIMIT,admit,bank,gpu_lock,sha256_file as H
from run_thin_mistral import CONST,g,history,sources
from thin_memory import bounds
from thin_packed_graph import Projections,Vocab
try:
    from harpq.thin_step import verify_packed
except ModuleNotFoundError as exc:
    if exc.name!="harpq.thin_step":raise
    from thin_step import verify_packed


def run(block,archived):
    cg,idle=admit()
    prior=Path(os.environ["F"])/"constant";op=prior/f"{block}.paired.json"
    assert H(prior/"audit.json")==CONST and H(op)==json.loads((prior/"audit.json").read_bytes())["receipts"][op.name]
    rows=json.loads(op.read_bytes())["rows"];inputs=Path(os.environ["I"]);assert H(inputs)==g.CAL_INPUT
    ids=np.fromfile(inputs,"<i8").reshape(64,64)
    if archived:
        from one_gpu import Live
        factory=lambda:Live("paired")
    else:
        os.environ["TWIN_SOURCE_EQ"]=os.environ["EQ"];os.environ["EQ"]=os.environ["TWIN"]
        from clock_twin_live import Live
        factory=lambda:Live("paired",first_use=True,ephemeral=True)
    opened,allowed=sources()
    e=factory();b=bank()
    ix={n:{"shape":list(v[1])} for n,v in b.spec.items() if not n.endswith(".weight")}
    net,state,order,shared,cfg=g.anchor_skeleton(ix,e)
    for n in sorted(shared):
        if n in ("lm_head.weight","model.embed_tokens.weight"):
            module,_,attr=n.removesuffix(".weight").rpartition(".")
            setattr(net.get_submodule(module),attr,Vocab(b,n,e.w[0]))
        else:
            module,attr=n.rsplit(".",1)
            setattr(net.get_submodule(module),attr,t.nn.Parameter(b.tensor(n),requires_grad=False))
    e.common=Projections(b,e,[n for n in order if b.spec[n][0] in b.rows])
    net.model.rotary_emb=g.MistralRotaryEmbedding(cfg,device="cuda");net.eval()
    assert (b.calls,b.paid,e.counters())==(67,182312960,(0,0))
    startup=dict(paid=b.paid,calls=b.calls,allocated=t.cuda.memory_allocated())
    records=[]
    def verify(r,j,ref):
        if r["hashes"]!=ref:
            raise ValueError(f"step {j} failed score/KV identity: {[a==z for a,z in zip(r['hashes'],ref)]}")
        verify_packed(r,j,ref)
    for row in rows:
        assert e.held()==0 and e.common.cache.bytes==0
        records.append(history(e,e.common,net,state,order,ids,row,verify=verify,extras=e.common.receipt))
        e.common.clear()
        print("verified packed history",row["row"],flush=True)
    assert opened==allowed and t.cuda.max_memory_reserved()<=LIMIT
    b.close()
    return dict(block=block,scope=cg.name,gpu=GPU,idle=idle,limit=LIMIT,inputs=g.CAL_INPUT,old=H(op),
                opened=sorted(p.name for p in opened),host=int((cg/"memory.peak").read_text()),peak=t.cuda.max_memory_reserved(),
                events=(cg/"memory.events").read_text(),envelope=bounds(cg),startup=startup,rows=records)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("evidence requires assertions")
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("block",type=int,choices=(0,1))
    p.add_argument("--archive-worker",action="store_true");a=p.parse_args()
    with gpu_lock(GPU),t.inference_mode(),t.jit.optimized_execution(False):v=run(a.block,a.archive_worker)
    with open(f"{a.block}.packed.json","x") as f:json.dump(v,f,sort_keys=True)
