"""Exact-quality static vs progressive full Mistral GPU-0 clock."""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

import clock_equal_cache as clock
from clock_paired_extents import Single
from harpq.equal_cache_clock import CAP, MIB, write_receipt
from harpq.integrity import sha256_file as digest
from harpq.mixtral_wsl import gpu_lock, verify_admission
from harpq.protected_lanes import lane_ranks
from harpq.static_lane_twin import TWIN_BILLS, TWIN_ORDERS, assess_twin
from single_pass_expand import _emit
from twin_common_bank import COMMON, Common, pack_common
from twin_weight_bank import TWIN, Fixed, pack_twin


class TwinClock(Single):
    def __init__(self, arm):
        self.static = arm == "twin"
        if not self.static:
            super().__init__(arm)
            return
        self.arm, self.paired, self.pending, self.visits, self.common = arm, False, None, [], {}
        self.w = torch.empty((2,14336,4096), device="cuda")
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        self.source = Fixed()
        self.ranks = [torch.as_tensor(lane_ranks(np.asarray(l, dtype="u1"),4096),device="cuda")
                      for l in self.source.lanes]
        torch.cuda.synchronize()
        self.fill_ns = time.perf_counter_ns()-start
        self.cold = [self.source.total,self.source.calls,self.source.cache.nbytes]
        assert self.cold == [CAP,50,CAP]

    def fill(self, i):
        if not self.static:
            return super().fill(i)
        self.visits.append(i)
        for j in range(0,112,8):
            v = self.source.get(14*i+j//8)
            if i%2:
                x, m, ranks, kind = v[:2621440], v[2621440:], self.ranks[i], 0
            else:
                x = m = ranks = v
                kind = 4
            _emit[(8192,)](x,m,x,ranks,self.w[0,128*j],kind,False,1024,enable_fp_fusion=False)


def validate(_engine=None):
    f = clock.env("TWIN")/"identity.json"
    v = json.loads(f.read_bytes())
    assert (v["gpu"],v["twin"],v["common"]) == (clock.g.GPU,TWIN,COMMON)
    verify_admission(clock.g.GPU, v["idle"])
    assert v["checks"] == {a:[64,m*MIB,c,f*MIB,n,CAP] for a,(m,c,f,n) in TWIN_BILLS.items()}
    return digest(f)


def guard(arm):
    root, p = clock.env("TWIN"), clock.env("P")
    forbidden = [clock.env("G")]
    if arm == "twin":
        forbidden += [root/"coupled.pack", root/"layout.json", clock.env("B")/"base.pack"]
        for base in (root,clock.env("PAIR")):
            forbidden += [base/"coupled.pack",base/"layout.json"]
        forbidden += [p/f for f in ("mid.pack","tail.pack","tail.idx","mid.idx","catalog.bin")]
        if "TWIN_SOURCE_EQ" in os.environ:
            forbidden += [clock.env("TWIN_SOURCE_EQ")/f for f in ("four.pack","four.idx")]
    else:
        forbidden += [root/"twin.pack",root/"twin.json"]
    bad = {os.path.abspath(v) for v in forbidden}
    names = {str(root/f):f for f in ("common.pack","coupled.pack","twin.pack")}
    opened = set()
    def inspect(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.path.abspath(os.fsdecode(args[0]))
            if path in bad:
                raise PermissionError("unexpected model source")
            if path in names:
                opened.add(names[path])
    sys.addaudithook(inspect)
    return opened


def audit():
    root = clock.env("TWIN")
    recs = []
    key = validate()
    probe = json.loads((root/"identity.json").read_bytes())
    for b, arms in enumerate(TWIN_ORDERS):
        for a in arms:
            f = root/f"{b}.{a}.json"
            r = json.loads(f.read_bytes())
            gv = json.loads((root/f"guard.{b}.{a}.json").read_bytes())
            assert [r["gpu"],r["identity"],r["arm"],r["block"]] == [clock.g.GPU,key,a,b]
            assert r["scope"] != probe["scope"] and [gv["arm"],gv["block"],gv["receipt"]] == [a,b,digest(f)]
            verify_admission(clock.g.GPU, r["idle"])
            recs.append(dict(r, opened=gv["opened"]))
    print(json.dumps(assess_twin(recs),sort_keys=True))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("pack", "identity", "audit"):
        sub.add_parser(cmd)
    p = sub.add_parser("run")
    p.add_argument("arm", choices=TWIN_BILLS)
    p.add_argument("block", type=int, choices=(0,1))
    args = ap.parse_args()
    if args.cmd == "pack":
        pack_twin()
        pack_common()
    else:
        # The paired reader and original clock write under EQ. It now contains
        # the linked paired files and the new identity, not the Q4 source bank.
        os.environ["TWIN_SOURCE_EQ"] = os.environ["EQ"]
        os.environ["EQ"] = os.environ["TWIN"]
        if args.cmd == "audit":
            audit()
        else:
            with gpu_lock(clock.g.GPU), torch.inference_mode(), torch.jit.optimized_execution(False):
                if args.cmd == "identity":
                    clock.identity(TwinClock, bills=TWIN_BILLS, arms=("paired","twin"),
                                   extra=lambda:dict(twin=digest(clock.env("EQ")/"twin.json"),
                                                     common=digest(clock.env("EQ")/"common.json")))
                else:
                    opened = guard(args.arm)
                    clock.run(args.arm,args.block,TwinClock,bills=TWIN_BILLS,verify=validate,
                              seal_last=True,common_factory=Common)
                    assert opened == {"common.pack","twin.pack" if args.arm=="twin" else "coupled.pack"}
                    root = clock.env("TWIN")
                    write_receipt(root/f"guard.{args.block}.{args.arm}.json",dict(arm=args.arm,block=args.block,
                                  opened=sorted(opened),receipt=digest(root/f"{args.block}.{args.arm}.json")))
