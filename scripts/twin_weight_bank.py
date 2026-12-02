"""Compact mixed Mistral gate/up bank used only by the exact-quality static control."""
import fcntl
from hashlib import sha256
import json
import mmap
import os
import struct

import torch

from budget_scope import cgroup
from clock_three_bit_decode import env
from equal_cache_source import Q4_BANK
from harpq.equal_cache_clock import CAP
from harpq.integrity import sha256_file as digest
from harpq.mistral_packing import native_checksum
from harpq.static_lane_twin import directory, fixed_groups
from paired_extent_source import PACK
from run_protected_lanes import catalog

TWIN = "6489b325fc7a6548f71a430240ff94ae3d713accb5bcc19cbe0c5f09eb6c5c94"


def checked(parts, blob, crc):
    p = 0
    for n, c, pin in parts:
        body = bytes(blob[p:p+n])
        if len(body) != n or crc(body) != c or sha256(body).digest() != pin:
            raise ValueError("twin stripe integrity mismatch")
        p += n
    if p != len(blob):
        raise ValueError("incomplete twin group index")


def pack_twin():
    cgroup(4)
    root, eq, pair, p = env("TWIN"), env("EQ"), env("PAIR"), env("P")
    assert digest(eq/"four.json") == Q4_BANK and digest(pair/"coupled.pack") == PACK
    four = json.loads((eq/"four.json").read_bytes())
    assert digest(eq/"four.pack") == four["pack"] and digest(eq/"four.idx") == four["index"]
    meta, lanes = catalog(p)
    assert digest(p/"mid.idx") == meta["files"]["mid.idx"][1]
    ix = (p/"mid.idx").read_bytes()
    q, pos = {}, 0
    for n, c, h in struct.iter_unpack("<II32s", (eq/"four.idx").read_bytes()):
        q[pos] = (n,c,h)
        pos += n
    crc = native_checksum(env("C"))
    rows = []
    with (eq/"four.pack").open("rb") as qp, (pair/"coupled.pack").open("rb") as mp, (root/"twin.pack").open("xb") as out:
        for k, (layer, _, n, _) in enumerate(fixed_groups()):
            f = mp if layer%2 else qp
            f.seek(k*n)
            raw = f.read(n)
            parts = []
            if layer%2:
                a, b = [], []
                for j in range(8):
                    c,d,h,z,parent = struct.unpack_from("<II32s32s32s", ix, (8*k+j)*104)
                    assert h == parent
                    a.append((327680,c,h))
                    b.append((139264,d,z))
                parts = a+b
            else:
                j = 0
                while j < n:
                    part = q[k*n+j]
                    parts.append(part)
                    j += part[0]
            assert len(raw) == n
            checked(parts, raw, crc)
            rows.append([[s,c,h.hex()] for s,c,h in parts])
            out.write(raw)
    with (root/"twin.json").open("x") as f:
        json.dump(dict(schema="HQTWIN01", rows=rows, lanes=lanes.tolist(),
                       pack=digest(root/"twin.pack")), f, sort_keys=True)
    assert digest(root/"twin.json") == TWIN


class Fixed:
    def __init__(self, *, admit=True):
        root = env("TWIN")
        index, f = root/"twin.json", root/"twin.pack"
        assert digest(index) == TWIN and f.stat().st_size == 1806 << 20
        catalog = json.loads(index.read_bytes())
        self.lanes = catalog["lanes"]
        self.rows = [[(n,c,bytes.fromhex(h)) for n,c,h in row] for row in catalog["rows"]]
        self.offset = directory()
        assert len(self.rows) == len(self.offset) == 448
        self.fd = os.open(f, os.O_RDONLY | os.O_DIRECT | os.O_NOFOLLOW)
        assert fcntl.fcntl(self.fd, fcntl.F_GETFL) & os.O_DIRECT
        self.buf = mmap.mmap(-1, 4718592)
        self.crc = native_checksum(env("C"))
        self.total = self.calls = 0
        self.cache = None
        if admit:
            self.admit()

    def admit(self):
        assert self.cache is None
        start, calls = self.total, self.calls
        self.cache = torch.empty(CAP, device="cuda", dtype=torch.uint8)
        for k, (_, n, c) in enumerate(self.offset):
            if c is not None:
                self.cache[c:c+n].copy_(self.fetch(k))
        assert self.total-start == self.cache.nbytes == CAP and self.calls-calls == 50

    def fetch(self, k):
        off, n, _ = self.offset[k]
        with memoryview(self.buf)[:n] as v:
            if os.preadv(self.fd, [v], off) != n:
                raise OSError("short twin read")
            self.calls += 1
            self.total += n
            checked(self.rows[k], v, self.crc)
            return torch.frombuffer(bytearray(v), dtype=torch.uint8).cuda()

    def get(self, k):
        _, n, c = self.offset[k]
        return self.fetch(k) if self.cache is None or c is None else self.cache[c:c+n]

    def close(self):
        self.buf.close()
        os.close(self.fd)
