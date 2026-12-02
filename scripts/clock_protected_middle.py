"""Full-graph HQLAN001 ready-session clock. See docs/MISTRAL_LANE_DECODE_CLOCK.md."""
import argparse
import fcntl
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path

import torch

import clock_three_bit_decode as clock
from audit_three_bit_decode_clock import audit as audit_base
from harpq.integrity import sha256_file as digest
from harpq.lane_decode_clock import assess
from harpq.mistral_packing import native_checksum
from harpq.protected_lanes import mask
from run_protected_lanes import catalog, weights

LANE_REF = "dbbc2e1e0ce6912f212f5d43ba043a716f9450b7747177bc5d4ec5c49b22c417"
LANE_ORACLE = "cd9058a5a8ca7b2c075437cae8c24dccbfce0d8f67d58dbc8b9cd0e47815fbb0"
NAMES = ("static.pack", "base.pack", "mid.pack")


class Reader(clock.Banks):
    def __init__(self):
        p, b, s = map(clock.env, ("P", "B", "S"))
        assert all(f.is_char_device() for f in (p/"tail.pack", p/"tail.idx", b/"res.pack"))
        assert digest(s/"manifest.json") == "0d8d2cfe74bca084f2d11deeed07c910214f0dd324fdb5250d03fd0691f349eb"
        meta, self.lanes = catalog(p)
        static = json.loads((s/"manifest.json").read_bytes())["files"]
        self.fds, self.calls = {}, dict.fromkeys(NAMES, 0)
        self.total = 0
        files = [(s/"static.pack", static["static.pack"]), (b/"base.pack", meta["base"]),
                 (p/"mid.pack", meta["files"]["mid.pack"])]
        for f, (length, pin) in files:
            assert f.stat().st_size == length and digest(f) == pin
            fd = os.open(f, os.O_RDONLY | os.O_DIRECT | os.O_NOFOLLOW)
            assert fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT
            self.fds[f.name] = fd
        assert digest(s/"index.bin") == static["index.bin"][1]
        assert digest(p/"mid.idx") == meta["files"]["mid.idx"][1]
        self.ix = [(p/"mid.idx").read_bytes(), (s/"index.bin").read_bytes()]
        self.crc = native_checksum(clock.env("C"))
        self.buf = mmap.mmap(-1, 8*458752)

    def read(self, name, row, count):
        assert count == 8 and row % 8 == 0 and 0 <= row <= 3576
        data = super().read(name, row, count)
        self.calls[name] += 1
        return data


class Engine(clock.Engine):
    def __init__(self, disk_factory):
        self.disk = disk_factory()
        self.common, self.pending, self.visits, self.bills = {}, None, [], []
        self.w = torch.empty((2, 14336, 4096), device="cuda")
        self.flags = [torch.tensor(mask(v, 4096), device="cuda") for v in self.disk.lanes]
        f = clock.env("P")/"oracle.json"
        assert digest(f) == LANE_ORACLE
        oracle = json.loads(f.read_bytes())
        self.arm = "harp"
        for i, role_hashes in enumerate(oracle["matrices"]):
            self.fill(i)
            for r, pin in enumerate(role_hashes):
                assert sha256(self.w[r].cpu().numpy()).hexdigest() == pin
        assert self.disk.total == 1596 << 20
        self.visits.clear()
        self.bills.clear()

    def fill(self, i):
        before = self.disk.calls.copy()
        if self.arm == "static":
            super().fill(i)
        else:
            assert self.arm == "harp"
            self.visits.append(i)
            for j in range(0, 112, 8):
                pair = [clock.to_gpu(self.disk.read(n, 112*i+j, 8)) for n in NAMES[1:]]
                z = weights(*pair, self.flags[i]).reshape(8, 2, 128, 4096)
                self.w[:, 128*j:128*(j+8)].copy_(z.transpose(0, 1).reshape(2, 1024, 4096))
        counts = [self.disk.calls[n]-before[n] for n in NAMES]
        assert counts == ([14, 0, 0] if self.arm == "static" else [0, 14, 14])
        self.bills.append((i, counts))


def trial(e, net, state, order, ids, refs, cg, live):
    ordinal = 0
    for row in range(-1, 4):
        for arm in (("harp", "static") if row % 2 else ("static", "harp")):
            assert not e.bills
            rec = clock.request(e, net, state, order, ids, refs[arm], arm, 4 if row < 0 else row, row < 0)
            assert len(e.bills) == 9*32
            for j, s in enumerate(rec["steps"]):
                entries = e.bills[32*j:32*(j+1)]
                assert [i for i, _ in entries] == list(range(32))
                s["streams"] = list(map(sum, zip(*(v for _, v in entries), strict=True)))
            rec.update(ordinal=ordinal, scope=cg.name, peak=torch.cuda.max_memory_reserved(),
                       common=live, policy="SQ3A0001" if arm == "static" else "HQLAN001")
            e.bills.clear()
            with Path(f"{row}.{arm}.json").open("x") as f:
                json.dump(rec, f, sort_keys=True)
            ordinal += 1


def audit(root):
    audit_base(root)
    rows = [json.loads((root/f"{row}.{arm}.json").read_bytes()) for row in range(-1, 4)
            for arm in (("harp", "static") if row % 2 else ("static", "harp"))]
    return assess(rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("clock", "audit"))
    if p.parse_args().mode == "clock":
        clock.run(engine_factory=Engine, disk_factory=Reader, trial=trial,
                  refinement=(clock.env("P")/"quality", LANE_REF))
    else:
        print(json.dumps(audit(Path.cwd()), sort_keys=True))
