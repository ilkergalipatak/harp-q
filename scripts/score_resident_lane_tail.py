"""WSL GPU-0 quality replay and audit for the bounded 210 MiB terminal cache."""
import argparse
import fcntl
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import struct
from types import SimpleNamespace
from unittest.mock import patch

from gguf.quants import Q4_K
import torch

import score_gguf_control as g
from audit_ffn_floor import scope
from audit_recoverable_confirmation import window_losses
from budget_scope import cgroup, read_bytes
from clock_protected_middle import LANE_ORACLE, LANE_REF
from harpq.integrity import sha256_file as digest
from harpq.lane_residency import classify, verify_residency
from harpq.mistral_packing import native_checksum
from harpq.mixtral_wsl import gpu_lock
from harpq.protected_lanes import mask
from learned_gate_external import TOOL
from run_protected_lanes import catalog, weights

SIZES = (327680, 139264, 122880)
def env(k):
    return Path(os.environ[k])


class Resident:
    def __init__(self, *, meter_each_read=True):
        self.meter_each_read = meter_each_read
        p = env("P")
        meta, self.lanes = catalog(p)
        self.crc = native_checksum(env("C"))
        self.fds, self.idx = [], []
        for f, size in zip((env("B")/"base.pack", p/"mid.pack", p/"tail.pack"), SIZES, strict=True):
            assert f.stat().st_size == 3584*size
            fd = os.open(f, os.O_RDONLY | os.O_DIRECT | os.O_NOFOLLOW)
            assert fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT
            self.fds.append(fd)
        for name in ("mid.idx", "tail.idx"):
            assert digest(p/name) == meta["files"][name][1]
            self.idx.append((p/name).read_bytes())
        self.buf = mmap.mmap(-1, 8*max(SIZES))
        self.bill = [0, 0, 0]
        self.tail = torch.empty((16, 112, SIZES[2]), device="cuda", dtype=torch.uint8)
        for i in range(0, 32, 2):
            for j in range(0, 112, 8):
                row = 112*i+j
                self.read(0, row)
                self.read(1, row)
                y = self.read(2, row)
                self.tail[i//2, j:j+8].copy_(torch.frombuffer(y, dtype=torch.uint8).reshape(8, -1))
        torch.cuda.synchronize()
        os.close(self.fds.pop())
        self.cold, self.bill = self.bill, [0, 0, 0]

    def read(self, k, row):
        size = SIZES[k]
        assert row % 8 == 0 and 0 <= row <= 3576
        guest = read_bytes() if self.meter_each_read else None
        with memoryview(self.buf)[:8*size] as v:
            assert os.preadv(self.fds[k], [v], size*row) == len(v)
            for j in range(8):
                c, m, a, b, dep = struct.unpack_from("<II32s32s32s", self.idx[0], 104*(row+j))
                assert a == dep
                crc, pin = (c, a) if k == 0 else (m, b)
                if k == 2:
                    crc, pin, parent = struct.unpack_from("<I32s32s", self.idx[1], 68*(row+j))
                    assert b == parent
                body = bytes(v[j*size:(j+1)*size])
                assert self.crc(body) == crc and sha256(body).digest() == pin
            data = bytearray(v)
        if guest is not None:
            assert read_bytes()-guest == len(data)
        self.bill[k] += len(data)
        return data


class Bank(g.Weights):
    def __init__(self, *args):
        super().__init__(*args)
        torch.cuda.set_per_process_memory_fraction((16<<30)/torch.cuda.get_device_properties(0).total_memory, 0)
        f = env("P")/"oracle.json"
        assert digest(f) == LANE_ORACLE
        self.middle = json.loads(f.read_bytes())["matrices"]
        self.store, self.pending, self.rows = Resident(), {}, []
        Bank.last = self

    def tensor(self, name):
        if not name.endswith(("mlp.gate_proj", "mlp.up_proj")):
            return super().tensor(name)
        i, r = int(name.split(".")[2]), int(name.endswith("up_proj"))
        if not self.pending:
            assert i == len(self.rows)
            w = torch.empty((2, 14336, 4096), device="cuda")
            flags = torch.tensor(mask(self.store.lanes[i], 4096), device="cuda")
            for j in range(0, 112, 8):
                a, m = [torch.frombuffer(self.store.read(k, 112*i+j), dtype=torch.uint8).cuda() for k in (0, 1)]
                y = None if i % 2 else self.store.tail[i//2, j:j+8]
                z = weights(a, m, flags, tail=y).reshape(8, 2, 128, 4096)
                w[:, 128*j:128*(j+8)].copy_(z.transpose(0, 1).reshape(2, 1024, 4096))
            self.rows.append(i)
            self.pending = {0: w[0], 1: w[1]}
        v = self.pending.pop(r)
        pin = sha256(v.cpu().numpy()).hexdigest()
        if i % 2:
            assert pin == self.middle[i][r]
        else:
            mat = self.ts[self.spec[name][0]].data
            h = sha256()
            for j in range(0, 14336, 128):
                h.update(Q4_K.dequantize_blocks(mat[j:j+128].reshape(-1, 144)))
            assert pin == h.hexdigest()
        self.audit[name] = ["HQLAN001" if i % 2 else "resident-terminal", i, r, pin]
        return v


def run(out=None, inputs=None):
    out = Path("quality") if out is None else out
    out.mkdir()
    with gpu_lock(g.GPU), patch.object(g, "Weights", Bank):
        g.run(SimpleNamespace(gguf=env("G"), lib=env("L"), inputs=env("I") if inputs is None else inputs, out=out))
    b = Bank.last
    assert b.rows == list(range(32)) and not b.pending and len(b.store.fds) == 2 and b.store.tail.is_cuda
    verify_residency(b.store.cold, b.store.bill, b.store.tail.nbytes)
    cg = cgroup(4)
    v = dict(cold=b.store.cold, stream=b.store.bill, cache=b.store.tail.nbytes, scope=cg.name,
             host=int((cg/"memory.peak").read_text()), device=torch.cuda.max_memory_reserved(),
             events=(cg/"memory.events").read_text(), gpu=g.GPU, checks=64, quality=digest(out/"result.json"),
             output=digest(out/"graph.npz"))
    with (Path("resident.json") if inputs is None else out/"reads.json").open("x") as f:
        if inputs is not None:
            v = dict(cold=v["cold"], warm=v["stream"], cache=v["cache"], scope=cg.name)
        json.dump(v, f, sort_keys=True)


def audit():
    rec = json.loads(Path("resident.json").read_bytes())
    verify_residency(rec["cold"], rec["stream"], rec["cache"])
    assert rec["gpu"] == g.GPU and rec["checks"] == 64 and 0 < rec["device"] <= 16 << 30
    assert 0 < rec["host"] <= 4 << 30
    ev = dict(v.split() for v in rec["events"].splitlines())
    assert ev["oom"] == ev["oom_kill"] == "0"
    arms = {"resident": (Path("quality"), rec["quality"]), "middle": (env("P")/"quality", LANE_REF),
            "q4": (env("R").parent/"q4-native", "f2e4aa5cc32a074f416859c2a0018fe057f329677e33a7a10ff678eb1e2ef06d"),
            "static": (env("S")/"quality", "7fe2985a704f324d1a878b5d8a832f42cf72b406cca11f4bdfc60c3db7a79670")}
    rows, receipts = {}, {}
    for key, (root, pin) in arms.items():
        f = root/"result.json"
        assert digest(f) == pin
        obj = json.loads(f.read_bytes())
        scope(obj)
        assert obj["inputs"] == g.CAL_INPUT and obj["gguf"] == g.GG
        if key == "q4":
            assert obj["tool"] == TOOL
        rows[key] = window_losses(root/("q4.npz" if key == "q4" else "graph.npz"), obj["output"])
        receipts[key] = obj
    assert len({v["scope"] for v in receipts.values()}) == 4
    v, ref = receipts["resident"], receipts["middle"]
    assert v["scope"] == rec["scope"] and v["output"] == rec["output"] and v["lib"] == ref["lib"]
    assert len(v["tensors"]) == len(ref["tensors"]) == 291
    for k, val in ref["tensors"].items():
        if k.endswith(("mlp.gate_proj", "mlp.up_proj")) and int(k.split(".")[2]) % 2 == 0:
            assert v["tensors"][k][:3] == ["resident-terminal", int(k.split(".")[2]), int(k.endswith("up_proj"))]
        else:
            assert v["tensors"][k] == val
    return classify(rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("run", "audit"))
    if ap.parse_args().mode == "run":
        run()
    else:
        print(json.dumps(audit(), sort_keys=True))
