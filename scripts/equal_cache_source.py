"""WSL equal-cache sources: preserve native Q4 bytes; authenticate all reads."""
from hashlib import sha256
import fcntl
import json
import mmap
import os
import struct

import gguf
from gguf.quants import Q4_K
import torch

from budget_scope import cgroup
from clock_three_bit_decode import env
from harpq.equal_cache_clock import CAP, split_extent
from harpq.integrity import sha256_file as digest
from harpq.mistral_packing import native_checksum
from score_gguf_control import GG

Q4_BANK = "35b4991a40a02449c94357acb14dbd2f90fbbf841edb3bea66603a787cd00bc9"
STATIC = "0d8d2cfe74bca084f2d11deeed07c910214f0dd324fdb5250d03fd0691f349eb"


def pack():
    cgroup(4)
    assert digest(env("G")) == GG
    root = env("EQ")
    bank, index = root/"four.pack", root/"four.idx"
    crc = native_checksum(env("C"))
    ts = {v.name: v for v in gguf.GGUFReader(str(env("G"))).tensors}
    matrices = []
    with bank.open("xb") as out, index.open("xb") as ix:
        for i in range(32):
            hashes = [sha256(), sha256()]
            for j in range(112):
                parts = []
                for r, role in enumerate(("gate", "up")):
                    v = ts[f"blk.{i}.ffn_{role}.weight"]
                    assert v.tensor_type.name == "Q4_K" and v.data.shape == (14336, 2304)
                    q = v.data[128*j:128*(j+1)].reshape(-1, 144)
                    parts.append(q.tobytes())
                    hashes[r].update(Q4_K.dequantize_blocks(q))
                wire = b"".join(parts)
                pos = 0
                for n in split_extent(out.tell(), len(wire)):
                    seg = wire[pos:pos+n]
                    ix.write(struct.pack("<II32s", n, crc(seg), sha256(seg).digest()))
                    pos += n
                out.write(wire)
            matrices.append([s.hexdigest() for s in hashes])
    assert bank.stat().st_size == 2016 << 20 and index.stat().st_size == 3585*40
    rec = dict(source=GG, pack=digest(bank), index=digest(index),
               size=bank.stat().st_size, matrices=matrices)
    with (root/"four.json").open("x") as f:
        json.dump(rec, f, sort_keys=True)
    assert digest(root/"four.json") == Q4_BANK


class Flat:
    def __init__(self, arm):
        self.size = {"three": 458752, "four": 589824}[arm]
        self.group = 8*self.size
        self.crc = native_checksum(env("C"))
        self.calls = self.total = offset = 0
        self.records = {}
        if arm == "three":
            p = env("S")
            assert digest(p/"manifest.json") == STATIC
            meta = json.loads((p/"manifest.json").read_bytes())["files"]
            assert digest(p/"index.bin") == meta["index.bin"][1]
            records = ((self.size, c, h) for c, h in struct.iter_unpack("<I32s", (p/"index.bin").read_bytes()))
            f = p/"static.pack"
        else:
            p = env("EQ")
            assert digest(p/"four.json") == Q4_BANK
            meta = json.loads((p/"four.json").read_bytes())
            assert digest(p/"four.idx") == meta["index"]
            records = struct.iter_unpack("<II32s", (p/"four.idx").read_bytes())
            f = p/"four.pack"
        for n, c, h in records:
            self.records[offset] = n, c, h
            offset += n
        assert CAP in self.records and offset == self.size*3584 == f.stat().st_size
        self.fd = os.open(f, os.O_RDONLY | os.O_DIRECT | os.O_NOFOLLOW)
        assert fcntl.fcntl(self.fd, fcntl.F_GETFL) & os.O_DIRECT
        self.buf = mmap.mmap(-1, self.group)
        self.cache = torch.empty(CAP, dtype=torch.uint8, device="cuda")
        for start in range(0, CAP, self.group):
            end = min(start+self.group, CAP)
            self.cache[start:end].copy_(self.fetch(start, end))
        assert self.total == self.cache.nbytes == CAP

    def fetch(self, start, end):
        assert 0 < end-start <= self.group and not (start % 4096 or end % 4096)
        with memoryview(self.buf)[:end-start] as v:
            assert os.preadv(self.fd, [v], start) == len(v)
            self.calls += 1
            self.total += len(v)
            p = start
            while p < end:
                n, crc, pin = self.records[p]
                chunk = bytes(v[p-start:p-start+n])
                assert len(chunk) == n and self.crc(chunk) == crc and sha256(chunk).digest() == pin
                p += n
            assert p == end
            return torch.frombuffer(bytearray(v), dtype=torch.uint8).cuda()

    def at(self, row):
        start, end = row*self.size, (row+8)*self.size
        if end <= CAP:
            return self.cache[start:end]
        if start >= CAP:
            return self.fetch(start, end)
        return torch.cat((self.cache[start:CAP], self.fetch(CAP, end)))


def four(raw):
    b = raw.reshape(-1, 144)
    a, n, c = b[:, 4:8], b[:, 8:12], b[:, 12:16]
    sc = torch.cat((a & 63, (c & 15) | ((a >> 2) & 48)), 1)
    mn = torch.cat((n & 63, (c >> 4) | ((n >> 2) & 48)), 1)
    step = b[:, :2].contiguous().view(torch.float16).float()*sc
    off = b[:, 2:4].contiguous().view(torch.float16).float()*mn
    q = b[:, 16:].reshape(-1, 4, 32)
    q = torch.stack((q & 15, q >> 4), 2).reshape(-1, 8, 32)
    return (step[:, :, None]*q.float()-off[:, :, None]).reshape(-1, 128, 4096)
