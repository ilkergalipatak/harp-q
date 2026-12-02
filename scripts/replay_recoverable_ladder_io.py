"""WSL/ext4 storage-only replay. No GPU, language scores or wall-clock claims.

Run in a private 4 GiB/no-swap systemd scope; pass BANK, PLAN_DIR, GGUF and
a fresh output filename. Bytes after physical EOF are zero only in the hash
of the delivered page stream, never credited as bytes returned by preadv.
"""
import argparse
from contextlib import ExitStack
import fcntl
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path

import gguf
import numpy as np

from budget_scope import cgroup
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.recoverable_ladder import COUNTS, SEAL, eof_padding
from read_recoverable_pairs import MANIFEST
from score_llama_control import GGUF

PAGE = 4096


def chunks(spans):
    runs = []
    for file, low, end in sorted(spans):
        if runs and runs[-1][0] == file and low <= runs[-1][2]:
            runs[-1][2] = max(runs[-1][2],end)
        else:
            runs.append([file,low,end])
    for file, low, end in runs:
        while low < end:
            stop = min(end,low+512)
            yield file, low*PAGE, (stop-low)*PAGE
            low = stop


def guest_bytes():
    return int(next(s.split()[1] for s in Path("/proc/self/io").read_text().splitlines()
                    if s.startswith("read_bytes:")))


def measure(extents):
    total = sum(n for _,_,n in extents)
    cold_digest, rows = None, []
    with ExitStack() as stack:
        fds = {}
        for p in {path for path,_,_ in extents}:
            fd = os.open(p,os.O_RDONLY|os.O_DIRECT|os.O_NOFOLLOW)
            stack.callback(os.close,fd)
            if not fcntl.fcntl(fd,fcntl.F_GETFL) & os.O_DIRECT:
                raise ValueError("not direct")
            fds[p] = (fd, os.fstat(fd).st_size)
        scratch = stack.enter_context(mmap.mmap(-1,2<<20))
        def fetch(p, offset, view):
            fd, size = fds[p]
            got = os.preadv(fd,[view],offset)
            pad = eof_padding(offset,len(view),got,size)
            if pad:
                view[got:] = bytes(pad)
            return got
        for cap in (0,256<<20,512<<20):
            with ExitStack() as temporary:
                cache = temporary.enter_context(mmap.mmap(-1,cap)) if cap else None
                before = guest_bytes()
                pos = 0
                for p, off, n in extents:
                    if pos == cap:
                        break
                    keep = min(n,cap-pos)
                    if fetch(p,off,memoryview(cache)[pos:pos+keep]) != keep:
                        raise ValueError("cache prefix crossed EOF")
                    pos += keep
                after = guest_bytes()
                if pos != cap or after-before < cap:
                    raise ValueError("unfunded warm-cache preload")
                digest, misses, pos = sha256(), 0, 0
                for p, off, n in extents:
                    hit = min(n,max(0,cap-pos))
                    if hit:
                        digest.update(memoryview(cache)[pos:pos+hit])
                    if hit < n:
                        view = memoryview(scratch)[:n-hit]
                        try:
                            misses += fetch(p,off+hit,view)
                            digest.update(view)
                        finally:
                            view.release()
                    pos += n
                guest = guest_bytes()-after
                pin = digest.hexdigest()
                if (pos != total or not 0 <= total-cap-misses < PAGE or guest < misses or
                        cold_digest not in (None,pin)):
                    raise ValueError("byte bill or warm/cold equivalence failure")
                cold_digest = pin
                rows.append([cap,after-before,misses,guest,pin,total-cap])
    return rows


def run(bank,plans,source):
    scope = cgroup(4)
    meta = json.loads(bound_bytes(bank/"manifest.json",MANIFEST,4096))["files"]
    if sha256_file(source) != GGUF or any(sha256_file(bank/k)!=meta[k][1] for k in ("base.pack","res.pack")):
        raise ValueError("wrong source")
    policy = json.loads(bound_bytes(plans/"seal.json",SEAL,2048))
    ts = {x.name:x for x in gguf.GGUFReader(str(source)).tensors}
    native = []
    for i in range(32):
        for role in ("gate","up"):
            t = ts[f"blk.{i}.ffn_{role}.weight"]
            if t.n_bytes != 33030144:
                raise ValueError("wrong native extent")
            native.append((source,t.data_offset//PAGE,(t.data_offset+t.n_bytes+PAGE-1)//PAGE))
    rows = {"static":measure(list(chunks(native)))}
    for n in COUNTS:
        raw = bound_bytes(plans/f"{n}.bits",policy[str(n)],448)
        flags = np.unpackbits(np.frombuffer(raw,"u1"),bitorder="little")
        spans = [(bank/"base.pack",0,3584*80)]
        spans.extend((bank/"res.pack",int(j)*64,(int(j)+1)*64) for j in np.flatnonzero(flags))
        rows[str(n)] = measure(list(chunks(spans)))
    return dict(rows=rows,scope=scope.name,host_peak=int((scope/"memory.peak").read_text()),
                events=(scope/"memory.events").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("bank","plans","source","out"):
        parser.add_argument(k,type=Path)
    args = parser.parse_args()
    result = run(args.bank,args.plans,args.source)
    with args.out.open("x") as f:
        json.dump(result,f,sort_keys=True)
