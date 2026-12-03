"""One real request; target buffers are filled by the chosen independent disk source."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch as t
from transformers.cache_utils import DynamicCache
import score_gguf_control as g
from budget_scope import read_bytes
from certify_thin_common import bank as common_bank
from thin_packed_graph import HostProjections,Vocab
from screen_middle_purchase import GPU,cgroup,check_idle,digest,gpu_lock,pinned,verify_cuda_mask,write_json
from serve_middle_bank import Bank,BANK


def tensor_hash(x):
    return sha256(x.detach().contiguous().cpu().numpy()).hexdigest()


class Engine:
    def __init__(self,gate):
        self.gate=gate;self.pending=None
        self.w=t.empty((2,14336,4096),device="cuda",dtype=t.float32)
        self.matrices={};self.locals=[]

    def linear(self,name,x,unused):
        if name in self.common:return t.nn.functional.linear(x,self.common[name])
        i=int(name.split(".")[2])
        if name.endswith(".gate_proj"):
            assert self.pending is None
            for j in range(14):
                z=self.gate.get(14*i+j)
                self.w[:,j*1024:(j+1)*1024].copy_(z.reshape(8,2,128,4096).transpose(0,1).reshape(2,1024,4096))
            if self.gate.j in (0,3):
                # Complete FP32 matrices as consumed by the GEMM, bounded host copy.
                for r in (0,1):
                    h=sha256()
                    for rows in self.w[r].split(512):h.update(rows.cpu().numpy())
                    self.matrices[f"{self.gate.j}:{i}:{r}"]=h.hexdigest()
            self.pending=i;which=0
        else:
            assert name.endswith(".up_proj") and self.pending==i
            self.pending=None;which=1
        y=t.nn.functional.linear(x,self.w[which]);self.locals.append(tensor_hash(y));return y


def run(arm):
    root=Path.cwd(); allowed={p.resolve() for p in (root/arm).glob("*.pack")}
    allowed.add((Path(os.environ["TWIN"])/"common.pack").resolve());opened=set()
    def guard(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes)):return
        p=Path(os.fsdecode(args[0]))
        if p.suffix in (".pack",".gguf",".safetensors"):
            dest=p.resolve()
            if dest not in allowed:raise PermissionError("weight source outside selected bank: "+p.name)
            opened.add(dest)
    sys.addaudithook(guard)
    cg=cgroup(4);idle=check_idle(GPU);verify_cuda_mask(GPU)
    t.cuda.set_per_process_memory_fraction((4<<30)/t.cuda.get_device_properties(0).total_memory)
    t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
    ids=np.frombuffer(pinned(Path(os.environ["I"]),g.CAL_INPUT),"<i8").reshape(64,64)[0]
    gate=Bank(arm);b=common_bank();e=Engine(gate)
    shapes={n:{"shape":list(v[1])} for n,v in b.spec.items() if not n.endswith(".weight")}
    net,state,order,shared,cfg=g.anchor_skeleton(shapes,e)
    for n in sorted(shared):
        if n in ("lm_head.weight","model.embed_tokens.weight"):
            path,_,attr=n.removesuffix(".weight").rpartition(".")
            setattr(net.get_submodule(path),attr,Vocab(b,n,e.w[0]))
        else:
            path,attr=n.rsplit(".",1);setattr(net.get_submodule(path),attr,t.nn.Parameter(b.tensor(n),requires_grad=False))
    e.common=HostProjections(b,e,[n for n in order if b.spec[n][0] in b.rows])
    net.model.rotary_emb=g.MistralRotaryEmbedding(cfg,device="cuda");net.eval()
    assert (b.calls,b.paid)==(67,182312960) and gate.paid==0
    prior=Path("../language-dual.npy");ref_record=json.loads(pinned(Path("../language-dual.json"),
        "fdcaf330474626b964af2e7165d1033ab80a23828e1895961e206a957104bdf1"))
    assert digest(prior)==ref_record["sha"];losses=np.load(prior,allow_pickle=False)[0]
    steps=[];kv=DynamicCache()
    for j in range(9):
        state.names.clear();e.locals.clear();cp=b.paid;gp=gate.paid
        x=t.from_numpy((ids[:16] if j==0 else ids[15+j:16+j]).copy()).cuda()[None,:]
        guest0=read_bytes();gate.start(j)
        y=net(input_ids=x,use_cache=True,past_key_values=kv)
        assert y.past_key_values is kv and state.names==order and e.pending is None and len(e.locals)==64
        scores=y.logits[0,-1].contiguous()
        actual=float(t.logsumexp(scores.double(),0)-scores[int(ids[16+j])])
        assert abs(actual-losses[j])<.004,(j,actual,losses[j])
        kh=sha256()
        for v in list(kv.key_cache)+list(kv.value_cache):
            assert v.is_cuda and v.shape==(1,8,16+j,128)
            kh.update(v.contiguous().cpu().numpy())
        assert len(kv.key_cache)==len(kv.value_cache)==32
        t.cuda.synchronize();guest=read_bytes()-guest0
        delta=b.paid-cp;target=gate.paid-gp
        assert delta==(2071461888 if not j else 597491712) and guest>=delta+target
        assert (e.common.cache.bytes,e.common.ram.bytes)==(1073479680,400490496)
        held=gate.held(); assert held==(0 if not 3<=j<=6 else (220200960 if arm=="split" else 219807744))
        steps.append(dict(j=j,gate=target,common=delta,guest=guest,held=held,loss=actual,
                          top=int(scores.argmax()),scores=tensor_hash(scores),kv=kh.hexdigest(),local=list(e.locals)))
        print("verified forward",j,"gate",target,"common",delta,flush=True)
    assert opened==allowed and len(e.matrices)==128 and not gate.cache
    write_json(f"trace-{arm}.json",dict(reads=gate.trace,hits=gate.hits))
    write_json(f"live-{arm}.json",dict(arm=arm,gpu=GPU,idle=idle,row=0,scope=cg.name,input=g.CAL_INPUT,banks=BANK,
        opened=sorted(str(p.name) for p in opened),startup=182312960,steps=steps,matrices=e.matrices,
        trace=digest(Path(f"trace-{arm}.json")),host_peak=int((cg/"memory.peak").read_text()),
        events=(cg/"memory.events").read_text(),gpu_peak=t.cuda.max_memory_reserved()))
    gate.close();b.close()


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require assertions")
    with gpu_lock(GPU),t.inference_mode():run(sys.argv[1])
