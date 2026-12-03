"""Opt-in, single-bank experiment; the historical worker and both crypto checks stay intact."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
from unittest.mock import patch
from paired_io import Raw
import thin_packed_graph as graph
from run_lane_auth_clock import clock, GPU, gpu_lock, torch
from harpq.integrity import sha256_file as digest
from ram_exchange import VerifiedPairs, choose_exchange
from exchange_receipt import DESIGN, GROUPS, DONORS, PAID, check_step
try:import harpq.host_extents as verified
except ModuleNotFoundError as exc:
    if exc.name!="harpq.host_extents":raise
    import host_extents as verified


def run(panel,swap):
    design=Path(os.environ["EX"])/"design.json"
    assert digest(design)==DESIGN
    plan=json.loads(design.read_bytes())
    read=Raw.read

    class Exchange(graph.HostProjections):
        def __init__(self,b,e,names):
            super().__init__(b,e,names)
            bank=e.bank
            sizes=tuple(8*s for s in bank.sz[:2])
            give,ix=choose_exchange(self.ram.plan,sum(sizes),448)
            rows=[8*i for i in ix]
            assert rows==plan["rows"] and len(ix)==GROUPS and len(give)==DONORS
            assert {n:self.ram.plan[n] for n in give}==plan["donors"]
            assert not self.ram.values and sum(self.ram.plan.pop(n) for n in give)==PAID
            self.pairs=bank.exchange=VerifiedPairs(rows,sizes)
            self.pair_prev=(0,0)

        def receipt(self):
            v=super().receipt()
            cur=(self.pairs.hit_bytes,self.pairs.hits)
            v.update(pairs=[self.pairs.bytes,len(self.pairs.values)],
                     pair_hits=[a-b for a,b in zip(cur,self.pair_prev,strict=True)])
            assert self.pairs.pending is None
            self.pair_prev=cur
            return v

        def clear(self):
            assert self.pairs.pending is None
            super().clear(); self.pairs.clear(); self.pair_prev=(0,0)
            assert self.pairs.bytes==0 and not self.pairs.values

    def read_pair(bank,k,row):
        # Occurs below FirstPr/Once: their terminal eligibility, fill-on-first-use
        # and GPU uploads run exactly as before, even when a pair is a RAM hit.
        pairs=bank.exchange
        if row not in pairs.rows and pairs.pending is None:
            return read(bank,k,row)
        return pairs.read(k,row,lambda s,r:read(bank,s,r))

    with gpu_lock(GPU),torch.inference_mode(),torch.jit.optimized_execution(False),ExitStack() as ctx:
        if swap:
            ctx.enter_context(patch.object(graph,"HostProjections",Exchange))
            ctx.enter_context(patch.object(verified,"validate_host_step",check_step))
            ctx.enter_context(patch.object(Raw,"read",read_pair))
        clock(panel%2,2,panel=panel)


if __name__=="__main__":
    import argparse
    if not __debug__:raise RuntimeError("evidence requires assertions")
    p=argparse.ArgumentParser();p.add_argument("panel",type=int,choices=range(4))
    p.add_argument("swap",type=int,choices=(0,1));a=p.parse_args();run(a.panel,a.swap)
