"""WSL-local authenticated HQLANE-PAIR-1 bank (no network or weights in Git)."""
import fcntl
from hashlib import sha256
import json
import mmap
import os
import struct

import torch

from budget_scope import cgroup
from clock_three_bit_decode import env
from harpq.integrity import sha256_file as digest
from harpq.mistral_packing import native_checksum
from harpq.paired_extent import GroupCursor, extent, verify_group
from run_protected_lanes import catalog
from score_resident_lane_tail import SIZES

LAYOUT = "ee3c1f13404285dd36e907c8f143a9533772d013de499515deb54bd8a871b532"
PACK = "0c31df96f503a912aafd3276c493c09ff141472ffdaa4870f8e666baf2ca6276"


def pack():
    cgroup(4)
    q, p = env("EQ"), env("P")
    meta, _ = catalog(p)
    pins = [meta["base"][1], meta["files"]["mid.pack"][1]]
    paths = [env("B")/"base.pack", p/"mid.pack"]
    lengths = [8*s for s in SIZES[:2]]
    for f, n, pin in zip(paths, lengths, pins, strict=True):
        assert f.stat().st_size == 448*n and digest(f) == pin
    dest = q/"coupled.pack"
    with paths[0].open("rb") as a, paths[1].open("rb") as m, dest.open("xb") as out:
        for _ in range(448):
            for f, n in zip((a, m), lengths, strict=True):
                body = f.read(n)
                assert len(body) == n
                out.write(body)
    restored = [sha256(), sha256()]
    with dest.open("rb") as f:
        for _ in range(448):
            for h, n in zip(restored, lengths, strict=True):
                body = f.read(n)
                assert len(body) == n
                h.update(body)
        assert not f.read(1)
    assert [h.hexdigest() for h in restored] == pins and digest(dest) == PACK
    rec = dict(schema="HQLANE-PAIR-1", groups=448, group_bytes=lengths, source=pins,
               index=digest(p/"mid.idx"), size=dest.stat().st_size, pack=PACK)
    with (q/"layout.json").open("x") as f:
        json.dump(rec, f, sort_keys=True)
    assert digest(q/"layout.json") == LAYOUT


class PairedSource:
    def __init__(self, *, meter_each_read=False, admit=True):
        if meter_each_read:
            raise ValueError("this clock meters guest bytes around each complete forward")
        q, p = env("EQ"), env("P")
        assert digest(q/"layout.json") == LAYOUT
        meta, self.lanes = catalog(p)
        self.crc = native_checksum(env("C"))
        self.idx = []
        for name in ("mid.idx", "tail.idx"):
            assert digest(p/name) == meta["files"][name][1]
            self.idx.append((p/name).read_bytes())
        self.buffers = [mmap.mmap(-1, 8*s) for s in SIZES]
        self.fd = []
        for path, size in ((q/"coupled.pack", 1596 << 20), (p/"tail.pack", 3584*SIZES[2])):
            assert path.stat().st_size == size
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECT)
            assert fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT
            self.fd.append(fd)
        self.bill, self.calls, self.total = [0, 0, 0], 0, 0
        self.cursor = GroupCursor(self._fetch, self._check)
        if admit:
            self._admit()

    def load_terminals(self):
        self.tail = torch.empty((16, 112, SIZES[2]), dtype=torch.uint8, device="cuda")
        for i in range(0, 32, 2):
            for j in range(0, 112, 8):
                row = 112*i+j
                for stage in (0, 1, 2):
                    self._fetch(row, stage)
                    body = self._check(row, stage)
                self.tail[i//2, j:j+8].copy_(torch.frombuffer(body, dtype=torch.uint8).reshape(8, -1))
        torch.cuda.synchronize()

    def _admit(self):
        self.load_terminals()
        os.close(self.fd.pop())
        assert (self.total, self.calls) == (1008 << 20, 672)
        self.cold, self.bill = self.bill, [0, 0, 0]
        self.total = self.calls = 0

    def _fetch(self, row, stage, *, together=False):
        offset, parent_len = extent(row, 1)
        if stage == 1:
            offset += parent_len
        elif stage == 2:
            offset = row*SIZES[2]
        parts = self.buffers[:2] if together else [self.buffers[stage]]
        expected = sum(map(len, parts))
        if os.preadv(self.fd[int(stage == 2)], parts, offset) != expected:
            raise OSError("short direct read")
        self.calls += 1
        self.total += expected

    def _check(self, row, stage):
        v, size = self.buffers[stage], SIZES[stage]
        if stage < 2:
            verify_group(self.idx[0], row, stage, v, size, self.crc)
        else:
            for j in range(8):
                crc, pin, parent = struct.unpack_from("<I32s32s", self.idx[1], 68*(row+j))
                wanted = struct.unpack_from("<II32s32s32s", self.idx[0], 104*(row+j))[3]
                body = v[j*size:(j+1)*size]
                if parent != wanted or self.crc(body) != crc or sha256(body).digest() != pin:
                    raise ValueError("invalid terminal or terminal dependency")
        self.bill[stage] += len(v)
        return bytearray(v)

    def base(self, row):
        return self.cursor.base(row)

    def read(self, stage, row):
        """A paired request: issue one preadv on parent, consume middle only after verifying parent."""
        return self.cursor.read(stage, row)

    def close(self):
        self.cursor = None
        for fd in self.fd:
            os.close(fd)
        self.fd.clear()
        for buf in self.buffers:
            buf.close()
