"""GPU-0 KV crossover: persist per-target losses and digests, not raw logit/KV arrays."""
from hashlib import sha256
import os
import numpy as np
import torch as t
from transformers.cache_utils import DynamicCache

from budget_scope import read_bytes
from harpq.kv_crossover import SOURCES
from score_first_use_language import clock, gpu_lock, run


def arrays(cache):
    return tuple(cache.key_cache)+tuple(cache.value_cache)


def seal(tensors):
    digest = sha256()
    for tensor in tensors:
        digest.update(tensor.contiguous().cpu().numpy())
    return digest.hexdigest()


def pair(cache):
    return [seal(cache.key_cache),seal(cache.value_cache)]


def score(e,net,state,order,ids,gold,row):
    def visit(j,cache,high,ref=None):
        pos = 15+j
        tok = ids[row:row+8,:16] if j==0 else ids[row:row+8,pos:pos+1]
        x = t.as_tensor(tok.copy(),device="cuda")
        old = e.held()
        ptr = [v.data_ptr() for v in arrays(cache)]
        io,p,n = read_bytes(),*e.counters()
        if bool(old)!=high:
            e.switch(high)
        assert e.counters()==(p,n) and ptr==[v.data_ptr() for v in arrays(cache)]
        e.visits.clear()
        state.names.clear()
        out = net(input_ids=x,past_key_values=cache,use_cache=True)
        y = out.logits[:,-1,:].contiguous()
        t.cuda.synchronize()
        guest = read_bytes()-io
        mb,c = (1806,672) if high and not old else (1596,448)
        assert (e.counters()[0]-p,e.counters()[1]-n,e.held())==(mb<<20,c,high*(210<<20))
        assert row==0 or guest==mb<<20
        assert out.past_key_values is cache and state.names==order and e.visits==list(range(32)) and e.pending is None
        kv = arrays(cache)
        assert len(kv)==64 and all(v.is_cuda and v.dtype==t.float32 and v.shape==(8,8,pos+1,128) for v in kv)
        target = t.as_tensor(ids[row:row+8,pos+1].copy(),device="cuda")
        known = y.gather(1,target[:,None])[:,0].double().cpu().numpy()
        lz = t.logsumexp(y.double(),dim=1).cpu().numpy()
        err = None if ref is None else max(float(np.max(abs(val-gold[ref][k][row:row+8,pos])))
                                          for k,val in (("known",known),("lz",lz)))
        assert err is None or err<.004
        loss = lz-known
        assert np.isfinite(loss).all() and loss.min()>=0
        return [j,mb,c,guest,old,e.held(),loss.tolist(),seal([y]),seal(kv),err]

    def drop():
        if e.held():
            before = e.counters()
            e.switch(False)
            assert not e.held() and e.counters()==before

    assert e.arm=="paired" and e.held()==0
    prefix,parents,stem = {},{},{}
    for s in "LH":
        cache = DynamicCache()
        prefix[s] = [visit(j,cache,s=="H",s) for j in range(3)]
        stem[s],parents[s] = cache,pair(cache)
        drop()
    assert all(l!=h for l,h in zip(parents["L"],parents["H"],strict=True))
    cells,incoming = {},{}
    for name,(ks,vs,high) in SOURCES.items():
        k,v = stem[ks].key_cache,stem[vs].value_cache
        cache = DynamicCache.from_legacy_cache(tuple((a.clone(),b.clone()) for a,b in zip(k,v,strict=True)))
        assert cache.get_seq_length()==18 and all(a.data_ptr()!=b.data_ptr()
                    for a,b in zip(arrays(cache),tuple(k)+tuple(v),strict=True))
        incoming[name] = pair(cache)
        assert incoming[name]==[parents[ks][0],parents[vs][1]]
        cells[name] = [visit(3,cache,high,ks if name in ("LL","HH") else None)]
        if name in ("LH","HH"):
            for j in range(4,9):
                cells[name].append(visit(j,cache,j<=6,"H" if name=="HH" and j<=6 else None))
        drop()
        assert all(pair(stem[s])==parents[s] for s in "LH")
    return dict(row=row,prefix=prefix,parents=parents,cells=cells,incoming=incoming)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions")
    os.environ["TWIN_SOURCE_EQ"] = os.environ["EQ"]
    os.environ["EQ"] = os.environ["TWIN"]
    with gpu_lock(clock.g.GPU),t.inference_mode(),t.jit.optimized_execution(False):
        run("paired",evaluator=score,panel="kv-crossover",include_high_reference=True)
