"""One GPU worker. The only live control input is one line per completed READY."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import run_middle_physical as original
from run_middle_seekable import Seek
from online_middle_lease import GRANTS, acquire
from physical_gate_index import parse_index
from price_online_lease import COMMON, COLD_EXTRA

t = original.t
OUT = Path(os.environ["OUT"])


class OnlineSource:
    def __init__(self, arm, cohorts):
        self.bank = original.Bank(arm) if arm == "split" else Seek(arm)
        self.cohorts = cohorts

    def grant(self, cap):
        if cap not in GRANTS: raise ValueError("unregistered grant")
        b = self.bank
        self.cap = cap
        self.wanted = set(self.cohorts[str(cap)])
        keep, missing = acquire(set(b.cache), self.wanted)
        before = t.cuda.memory_allocated()
        drop = sorted(set(b.cache) - keep)
        released = b.held()
        for k in drop: del b.cache[k]
        released -= b.held()
        if drop:
            t.cuda.synchronize()
            t.cuda.empty_cache()
        after = t.cuda.memory_allocated()
        assert before-after >= released and set(b.cache)==keep
        b.eligible = self.wanted
        b.j = -1
        raw = b.io(-1,-1,0,b.idxsize)
        assert sha256(raw).hexdigest() == b.pin
        b.index = parse_index(raw,b.size)
        return dict(kept=sorted(keep),fill=sorted(missing),evict=drop,released=released,
                    allocated_before=before,allocated_after=after)

    def get(self,k):
        # Delegate decoding unchanged. Just select the old decoder's low,
        # fill or high-without-insertion branch for this particular group.
        b=self.bank
        b.j = 7 if not self.cap else 3 if k in self.wanted and k not in b.cache else 4
        return b.get(k)


class Engine:
    def __init__(self,source):
        self.source=source;self.pending=None
        self.w=t.empty((2,14336,4096),device="cuda",dtype=t.float32)

    def linear(self,name,x,unused):
        if name in self.common: return t.nn.functional.linear(x,self.common[name])
        i=int(name.split(".")[2])
        if name.endswith(".gate_proj"):
            assert self.pending is None
            for j in range(14):
                z=self.source.get(14*i+j)
                self.w[:,j*1024:(j+1)*1024].copy_(z.reshape(8,2,128,4096).transpose(0,1).reshape(2,1024,4096))
            self.pending=i;which=0
        else:
            assert name.endswith(".up_proj") and self.pending==i
            self.pending=None;which=1
        return t.nn.functional.linear(x,self.w[which])


def model(source):
    b=original.common_bank();e=Engine(source)
    shapes={n:{"shape":list(v[1])} for n,v in b.spec.items() if not n.endswith(".weight")}
    net,state,order,shared,cfg=original.g.anchor_skeleton(shapes,e)
    for n in sorted(shared):
        if n in ("lm_head.weight","model.embed_tokens.weight"):
            path,_,attr=n.removesuffix(".weight").rpartition(".")
            setattr(net.get_submodule(path),attr,original.Vocab(b,n,e.w[0]))
        else:
            path,attr=n.rsplit(".",1)
            setattr(net.get_submodule(path),attr,t.nn.Parameter(b.tensor(n),requires_grad=False))
    e.common=original.HostProjections(b,e,[n for n in order if b.spec[n][0] in b.rows])
    net.model.rotary_emb=original.g.MistralRotaryEmbedding(cfg,device="cuda");net.eval()
    return b,e,net,state,order


def run(arm):
    assert arm in ("split","seekable")
    allowed={p.resolve() for p in Path(arm).glob("*.pack")}|{(Path(os.environ["TWIN"])/"common.pack").resolve()}
    opened=set()
    def guard(event,args):
        if event=="open" and isinstance(args[0],(str,bytes)):
            path=Path(os.fsdecode(args[0]))
            if path.suffix in (".pack",".gguf",".safetensors"):
                if path.resolve() not in allowed: raise PermissionError("weight outside selected source")
                opened.add(path.resolve())
    sys.addaudithook(guard)
    cg=original.cgroup(4);idle=original.check_idle(original.GPU);original.verify_cuda_mask(original.GPU)
    t.cuda.set_per_process_memory_fraction((4<<30)/t.cuda.get_device_properties(0).total_memory)
    t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
    ids=original.np.frombuffer(original.pinned(Path(os.environ["I"]),original.g.CAL_INPUT),"<i8").reshape(64,64)[1]
    cohorts=json.loads((OUT/"quote.json").read_bytes())["slots"][arm]
    source=OnlineSource(arm,cohorts);target=source.bank
    b,e,net,state,order=model(source)
    assert (b.calls,b.paid,target.paid)==(67,182312960,0)
    steps=[];traces=[];kv=original.DynamicCache()
    for j in range(10):
        state.names.clear()
        x=t.from_numpy((ids[:16] if j==0 else ids[15+j:16+j]).copy()).cuda()[None,:]
        cp,gp=b.paid,target.paid
        target.trace.clear();target.hits.clear()
        t.cuda.synchronize()
        print("READY",j,flush=True)
        line=sys.stdin.readline()
        if not line:raise EOFError("no current grant")
        guest0=original.read_bytes()
        start=perf_counter_ns()
        cap=int(line);admission=source.grant(cap)
        y=net(input_ids=x,use_cache=True,past_key_values=kv)
        t.cuda.synchronize()
        ns=perf_counter_ns()-start
        guest=original.read_bytes()-guest0
        assert y.past_key_values is kv and state.names==order and e.pending is None
        assert set(target.cache)==source.wanted and target.held()<=cap<<20
        assert (e.common.cache.bytes,e.common.ram.bytes)==(1073479680,400490496)
        common=b.paid-cp;gates=target.paid-gp
        assert common==COMMON+(0 if j else COLD_EXTRA) and guest>=gates+common
        scores=y.logits[0,-1].contiguous();assert t.isfinite(scores).all()
        nll=float(t.logsumexp(scores.double(),0)-scores[int(ids[16+j])])
        h=sha256()
        assert len(kv.key_cache)==len(kv.value_cache)==32
        for v in list(kv.key_cache)+list(kv.value_cache):
            assert v.is_cuda and v.shape==(1,8,16+j,128)
            h.update(v.contiguous().cpu().numpy())
        traces.append(dict(extents=[v[1:] for v in target.trace],hits=[v[1:] for v in target.hits]))
        steps.append(dict(j=j,cap=cap,ns=ns,common=common,gate=gates,guest=guest,held=target.held(),
                          admission=admission,loss=nll,scores=original.tensor_hash(scores),kv=h.hexdigest()))
        print("DONE",j,cap,ns,flush=True)
    assert opened==allowed and not target.cache
    original.write_json(OUT/f"trace-{arm}.json",traces)
    original.write_json(OUT/f"live-{arm}.json",dict(arm=arm,input=original.g.CAL_INPUT,row=1,gpu=original.GPU,
        idle=idle,scope=cg.name,events=(cg/"memory.events").read_text(),host=int((cg/"memory.peak").read_text()),
        gpu_peak=t.cuda.max_memory_reserved(),opened=sorted(p.name for p in opened),steps=steps,
        trace=original.digest(OUT/f"trace-{arm}.json"),startup=182312960))
    b.close();target.close()


if __name__=="__main__":
    if not __debug__:raise RuntimeError("checks required")
    with original.gpu_lock(original.GPU),t.inference_mode():run(sys.argv[1])
