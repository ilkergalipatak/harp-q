"""Calibration A only: score the exact short adaptive schedule, without timing it."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch as t
from transformers.cache_utils import DynamicCache

import clock_equal_cache as clock
from clock_twin_live import Common, LANE_REF, Live, guard, low_key, validate
from budget_scope import read_bytes
from harpq.equal_cache_clock import write_receipt
from harpq.integrity import sha256_file as digest
from harpq.mixtral_wsl import gpu_lock
from harpq.static_lane_twin import first_use_bill


def batch(e, net, state, order, ids, gold, row):
    ck = DynamicCache()
    steps = []
    assert e.held()==0 and row%8==0
    def kv():
        return tuple(ck.key_cache)+tuple(ck.value_cache)
    for j in range(9):
        pos = 15+j
        tok = ids[row:row+8,:16] if j==0 else ids[row:row+8,pos:pos+1]
        x = t.as_tensor(tok.copy(),device="cuda")
        before,io = e.counters(),read_bytes()
        ptr = [v.data_ptr() for v in kv()]
        if j in (3,7):
            e.switch(j==3)
        assert before==e.counters() and ptr==[v.data_ptr() for v in kv()]
        e.visits.clear()
        state.names.clear()
        out = net(input_ids=x,past_key_values=ck,use_cache=True)
        y = out.logits[:,-1,:].contiguous()
        t.cuda.synchronize()
        guest = read_bytes()-io
        _,_,payload,calls,held = first_use_bill(e.arm,j)
        paid,n = e.counters()
        assert (paid-before[0],n-before[1],e.held())==(payload,calls,held)
        assert row==0 or guest==payload
        assert out.past_key_values is ck and state.names==order and e.visits==list(range(32)) and e.pending is None
        assert len(kv())==64 and all(v.is_cuda and v.shape==(8,8,pos+1,128) and v.dtype==t.float32 for v in kv())
        target = t.as_tensor(ids[row:row+8,pos+1].copy(),device="cuda")
        known = y.gather(1,target[:,None])[:,0].double().cpu().numpy()
        lz = t.logsumexp(y.double(),dim=1).cpu().numpy()
        if j<=2:
            for name,val in (("known",known),("lz",lz)):
                assert np.max(abs(val-gold[name][row:row+8,pos]))<.004
        loss = lz-known
        assert np.isfinite(loss).all() and loss.min()>=0
        h = sha256()
        for v in kv():
            h.update(v.contiguous().cpu().numpy())
        steps.append([j,loss.tolist(),sha256(y.cpu().numpy()).hexdigest(),h.hexdigest(),payload>>20,calls,guest])
    return dict(row=row,steps=steps)


def run(arm, *, evaluator=batch, panel="language", include_high_reference=False):
    high,low = validate(),low_key()
    hi,ref = clock.reference("resident")
    p = clock.env("P")/"quality"
    assert digest(p/"result.json")==LANE_REF
    root = json.loads((p/"result.json").read_bytes())
    assert digest(p/"graph.npz")==root["output"] and digest(clock.env("I"))==root["inputs"]==clock.g.CAL_INPUT
    ids = np.fromfile(clock.env("I"),"<i8").reshape(64,64)
    with np.load(p/"graph.npz") as z:
        gold = {k:z[k] for k in ("known","lz")}
    if include_high_reference:
        with np.load(hi/"graph.npz") as z:
            gold = {"L":gold,"H":{k:z[k] for k in ("known","lz")}}
    cg,idle = clock.admit()
    opened = guard(arm)
    e = Live(arm,first_use=True)
    net,state,order,common = clock.common_graph(e,Common(None,clock.env("L")),ref)
    assert e.counters()==(0,0)
    rows = [evaluator(e,net,state,order,ids,gold,i) for i in range(0,64,8)]
    assert sorted(opened)==["common.pack","coupled.pack" if arm=="paired" else "twin.pack"]
    f = Path(f"0.{arm}.json")
    write_receipt(f,dict(arm=arm,block=0,panel=panel,inputs=clock.g.CAL_INPUT,
                        gpu=clock.g.GPU,idle=idle,scope=cg.name,device=t.cuda.max_memory_reserved(),
                        host=int((cg/"memory.peak").read_text()),events=(cg/"memory.events").read_text(),
                        common=common,cold=e.held(),initial=[0,0],high=high,low=low,rows=rows))
    write_receipt(Path(f"guard.0.{arm}.json"),dict(arm=arm,block=0,opened=sorted(opened),receipt=digest(f)))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions")
    os.environ["TWIN_SOURCE_EQ"] = os.environ["EQ"]
    os.environ["EQ"] = os.environ["TWIN"]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arm",choices=("paired","twin"))
    with gpu_lock(clock.g.GPU),t.inference_mode(),t.jit.optimized_execution(False):
        run(ap.parse_args().arm)
