"""GPU-0 replay: change precision and actually resize packed cache within a Mistral request."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
import torch as t
from transformers.cache_utils import DynamicCache

import clock_equal_cache as clock
from budget_scope import read_bytes
from clock_protected_middle import LANE_ORACLE, LANE_REF
from clock_static_twin import guard, validate
from clock_three_bit_decode import Engine, to_gpu
from harpq.equal_cache_clock import CAP, write_receipt
from harpq.first_use_groups import PairedAdmission, TransientTerminal, TwinAdmission
from harpq.integrity import sha256_file as digest
from harpq.mixtral_wsl import gpu_lock, verify_admission
from harpq.protected_lanes import lane_ranks
from harpq.static_lane_twin import TWIN_ORDERS, assess_live, constant_equivalence, ephemeral_bill, first_use_bill, live_bill
from paired_extent_source import PairedSource
from score_resident_lane_tail import SIZES
from single_pass_expand import _emit
from twin_common_bank import Common
from twin_weight_bank import Fixed


class FirstPaired(PairedAdmission, PairedSource):
    def load_terminals(self):
        self.ready = set()
        self.tail = t.empty((16,112,SIZES[2]),device="cuda",dtype=t.uint8)

    def store_terminal(self, row):
        self._fetch(row,2)
        checked = self._check(row,2)
        layer,j = divmod(row,112)
        self.tail[layer//2,j:j+8].copy_(t.frombuffer(checked,dtype=t.uint8).reshape(8,-1))


class EphemeralPaired(TransientTerminal, FirstPaired):
    def fetch_terminal(self,row):
        self._fetch(row,2)
        return to_gpu(self._check(row,2)).reshape(8,-1)


class FirstFixed(TwinAdmission, Fixed):
    def admit(self):
        self.ready = set()
        self.cache = t.empty(CAP,device="cuda",dtype=t.uint8)

    def write_slot(self, offset, length, value):
        self.cache[offset:offset+length].copy_(value)


class Live(Engine):
    def __init__(self, arm, *, first_use=False, ephemeral=False):
        self.arm, self.common, self.pending, self.visits = arm, {}, None, []
        self.ephemeral = ephemeral
        self.w = t.empty((2,14336,4096),device="cuda")
        source = (FirstPaired if first_use else PairedSource) if arm=="paired" else (FirstFixed if first_use else Fixed)
        if ephemeral and arm=="paired":
            source = EphemeralPaired
        self.source = source(admit=False)
        self.ranks = [t.as_tensor(lane_ranks(np.asarray(l,dtype="u1"),4096),device="cuda")
                      for l in self.source.lanes]
        self.attr = "tail" if arm=="paired" else "cache"
        setattr(self.source,self.attr,None)
        assert self.counters() == (0,0)

    def counters(self):
        return self.source.total,self.source.calls

    def held(self):
        v = getattr(self.source,self.attr)
        return 0 if v is None else v.nbytes

    def switch(self, high):
        if high:
            assert self.held() == 0
            if self.arm=="paired":
                self.source.load_terminals()
            else:
                self.source.admit()
        else:
            assert self.held() == CAP
            setattr(self.source,self.attr,None)
            t.cuda.synchronize()
            t.cuda.empty_cache()
        t.cuda.synchronize()

    def fill(self, i):
        self.visits.append(i)
        high = bool(self.held())
        for j in range(0,112,8):
            row = i*112+j
            if self.arm == "paired":
                x,m = [to_gpu(self.source.read(k,row)) for k in (0,1)]
                term = (high or self.ephemeral) and not i%2
                y = ((self.source.tail[i//2,j:j+8] if high else self.source.take_terminal(row))
                     if term else x)
                kind, rank = 0,self.ranks[i]
            else:
                v = self.source.get(row//8)
                term = False
                if i%2:
                    x,m,y,rank,kind = v[:2621440],v[2621440:],v,self.ranks[i],0
                else:
                    x=m=y=v
                    rank,kind = (v,4) if high or self.ephemeral else (self.ranks[i],5)
            _emit[(8192,)](x,m,y,rank,self.w[0,128*j],kind,term,1024,enable_fp_fusion=False)


def low_identity():
    cg,idle = clock.admit()
    oracle = clock.env("P")/"oracle.json"
    assert digest(oracle) == LANE_ORACLE
    hs = json.loads(oracle.read_bytes())["matrices"]
    e = Live("twin")  # Verify midpoint decoding at low; device cache is not needed.
    for i in range(32):
        e.fill(i)
        assert [sha256(w.cpu().numpy()).hexdigest() for w in e.w] == hs[i]
    assert e.held() == 0 and e.counters() == (1806<<20,448)
    write_receipt(clock.env("TWIN")/"low_identity.json",dict(gpu=clock.g.GPU,scope=cg.name,idle=idle,
                  checks=64,oracle=LANE_ORACLE,cache=0,bytes=e.source.total,calls=e.source.calls))


def request(e,net,state,order,ids,gold,row,warm,panel):
    ck = DynamicCache()
    def kv():
        return tuple(ck.key_cache)+tuple(ck.value_cache)
    steps = []
    assert e.held() == 0
    for j in range(9):
        pos = 15+j
        x = t.as_tensor(ids[row,:16].copy() if j==0 else ids[row,pos:pos+1].copy(),device="cuda")[None,:]
        e.visits.clear()
        state.names.clear()
        t.cuda.synchronize()
        p0,n0 = e.counters()
        pointers = [v.data_ptr() for v in kv()]
        old = e.held()
        io = read_bytes()
        start = time.perf_counter_ns()
        if panel=="constant" and j==0:
            e.switch(True)
        elif panel!="constant" and j in (3,7):
            e.switch(j==3)
        mid = time.perf_counter_ns()
        p1,n1 = e.counters()
        assert pointers == [v.data_ptr() for v in kv()]
        out = net(input_ids=x,past_key_values=ck,use_cache=True)
        y = out.logits[0,-1]
        top = int(y.argmax().item())
        t.cuda.synchronize()
        stop = time.perf_counter_ns()
        guest = read_bytes()-io
        p2,n2 = e.counters()
        bill = live_bill(e.arm,j) if panel=="bulk" else first_use_bill(e.arm,j,constant_high=panel=="constant")
        if panel=="ephemeral":
            bill = ephemeral_bill(e.arm,j)
        assert (p1-p0,n1-n0,p2-p1,n2-n1,e.held()) == bill and (warm or guest==p2-p0)
        if panel!="bulk" and e.held():
            assert len(e.source.ready)==(224 if e.arm=="paired" else 50)
        assert out.past_key_values is ck and e.visits==list(range(32)) and state.names==order and e.pending is None
        assert len(kv())==64 and all(v.is_cuda and v.shape==(1,8,pos+1,128) and v.dtype==t.float32 for v in kv())
        if panel=="ephemeral" or (panel!="constant" and j<=2):
            assert top==gold["top"][row,pos] and abs(float(t.logsumexp(y.double(),0))-gold["lz"][row,pos])<.004
            assert abs(float(y[int(ids[row,pos+1])])-gold["known"][row,pos])<.004
        h = sha256()
        for v in kv():
            h.update(v.contiguous().cpu().numpy())
        steps.append([j,stop-start,mid-start,p1-p0,n1-n0,p2-p1,n2-n1,guest,old,e.held(),sum(v.nbytes for v in kv()),
                      sha256(y.contiguous().cpu().numpy()).hexdigest(),h.hexdigest(),
                      t.cuda.memory_allocated(),t.cuda.memory_reserved()])
    if panel=="constant":
        e.switch(False)  # Tear down after all nine charged high forwards.
    return dict(row=row,warm=warm,steps=steps)


def low_key():
    path = clock.env("TWIN")/"low_identity.json"
    v = json.loads(path.read_bytes())
    assert v["gpu"]==clock.g.GPU and v["checks"]==64 and v["oracle"]==LANE_ORACLE
    verify_admission(clock.g.GPU,v["idle"])
    return digest(path)


def run(arm,block,panel):
    high,low = validate(),low_key()
    hi,ref = clock.reference("resident")
    p = clock.env("P")/"quality"
    assert digest(p/"result.json") == LANE_REF
    meta = json.loads((p/"result.json").read_bytes())
    assert digest(p/"graph.npz")==meta["output"] and meta["inputs"]==clock.g.CAL_INPUT
    assert digest(clock.env("I"))==clock.g.CAL_INPUT
    ids = np.fromfile(clock.env("I"),"<i8").reshape(64,64)
    with np.load((hi if panel=="ephemeral" else p)/"graph.npz") as z:
        gold = {k:z[k] for k in ("known","top","lz")}
    cg,idle = clock.admit()
    opened = guard(arm)
    e = Live(arm,first_use=panel!="bulk",ephemeral=panel=="ephemeral")
    bank = Common(None,clock.env("L"))
    net,state,order,live = clock.common_graph(e,bank,ref)
    assert e.counters()==(0,0)
    offset = 16 if panel=="fresh" else 0
    rows = [request(e,net,state,order,ids,gold,j+offset,j==4,panel) for j in (4,2*block,2*block+1)]
    assert opened=={"common.pack","coupled.pack" if arm=="paired" else "twin.pack"}
    write_receipt(Path(f"{block}.{arm}.json"),dict(arm=arm,block=block,rows=rows,gpu=clock.g.GPU,idle=idle,
          panel=panel,opened=sorted(opened),scope=cg.name,common=live,cold=e.held(),initial=[0,0],device=t.cuda.max_memory_reserved(),
          host=int((cg/"memory.peak").read_text()),events=(cg/"memory.events").read_text(),high=high,low=low))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions")
    os.environ["TWIN_SOURCE_EQ"] = os.environ["EQ"]
    os.environ["EQ"] = os.environ["TWIN"]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel",choices=("bulk","repeat","constant","fresh","ephemeral"),default="bulk")
    ap.add_argument("--constant-reference",type=Path,help="original sealed constant-high clock (ephemeral audit)")
    sub = ap.add_subparsers(dest="cmd",required=True)
    sub.add_parser("low-identity")
    sub.add_parser("audit")
    p = sub.add_parser("run")
    p.add_argument("arm",choices=("paired","twin"))
    p.add_argument("block",type=int,choices=(0,1))
    args = ap.parse_args()
    if args.cmd=="audit":
        high,low = validate(),low_key()
        if args.panel=="ephemeral":
            if args.constant_reference is None:
                ap.error("ephemeral audit requires --constant-reference")
            f = args.constant_reference/"audit.json"
            assert digest(f)=="263dea4cd6de3995d568ba2ec270068aebc02622c9f92ff14d426011fe503ace"
            const = json.loads(f.read_bytes())["receipts"]
        records = []
        for b,arms in enumerate(TWIN_ORDERS):
            for a in arms:
                r = json.loads(Path(f"{b}.{a}.json").read_bytes())
                assert (r["high"],r["low"],r["gpu"],r["arm"],r["block"]) == (high,low,clock.g.GPU,a,b)
                verify_admission(clock.g.GPU,r["idle"])
                if args.panel!="bulk":
                    assert r["opened"]==["common.pack","coupled.pack" if a=="paired" else "twin.pack"]
                if args.panel=="ephemeral":
                    old = args.constant_reference/f"{b}.{a}.json"
                    assert digest(old)==const[old.name]
                    constant_equivalence(r,json.loads(old.read_bytes()))
                records.append(r)
        print(json.dumps(assess_live(records,panel=args.panel),sort_keys=True))
    else:
        with gpu_lock(clock.g.GPU),t.inference_mode(),t.jit.optimized_execution(False):
            low_identity() if args.cmd=="low-identity" else run(args.arm,args.block,args.panel)
