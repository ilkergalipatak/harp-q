"""Private HQGRP001 layout. HQRPAIR1 indices always refer to logical rows."""
import struct
from hashlib import sha256
from itertools import permutations
import numpy as np

HEADER = struct.Struct("<8sIII32s")


def sibling_order(mask):
    if type(mask) is not int or not 0 <= mask < 256:
        raise ValueError("expected one unsigned group mask")
    return tuple(sorted(range(8), key=lambda i: not (mask & (1 << i))))


def catalog(manifest, centers, stride, bank_sha):
    parts = (manifest, centers, stride)
    digest = bytes.fromhex(bank_sha)
    if len(digest) != 32 or any(not isinstance(p,bytes) or not p for p in parts):
        raise ValueError("invalid catalog dependencies")
    raw = HEADER.pack(b"HQGRP001", *map(len,parts), digest) + b"".join(parts)
    if len(raw)>4096:
        raise ValueError("catalog no longer fits its charged page")
    return raw.ljust(4096,b"\0")


def open_catalog(raw, manifest, centers, stride, bank_sha):
    if raw != catalog(manifest, centers, stride, bank_sha):
        raise ValueError("grouped bank or catalog does not match the pinned dependencies")


def _groups(source, masks, size):
    if type(size) is not int or size<=0 or not isinstance(masks,bytes) or not masks:
        raise ValueError("invalid packet size or layout mask")
    for mask in masks:
        block = [source.read(size) for _ in range(8)]
        if any(len(b)!=size for b in block):
            raise ValueError("incomplete sibling group")
        yield sibling_order(mask), block
    if source.read(1):
        raise ValueError("unexpected extra packet data")


def reorder(source, dest, masks, size):
    for order, block in _groups(source, masks, size):
        for logical in order:
            if dest.write(block[logical])!=size:
                raise OSError("incomplete bank write")


def inverse_digest(source, masks, size, check):
    digest=sha256()
    for group,(order,physical) in enumerate(_groups(source,masks,size)):
        restored=dict(zip(order,physical,strict=True))
        for j in range(8):
            check(8*group+j,restored[j])
            digest.update(restored[j])
    return digest.hexdigest()


def analyze(rows):
    arms=("static","harp","group")
    orders=list(permutations(arms))
    times={a:[] for a in arms}
    if len(rows)!=21 or len({r["scope"] for r in rows})!=1:
        raise ValueError("missing arm or mixed sessions")
    for i in range(-1,6):
        digests={}
        for a,r in zip(orders[max(0,i)],rows[3*(i+1):3*(i+2)],strict=True):
            if (r["arm"]!=a or r["row"]!=(6 if i<0 else i) or r["warm"]!=(i<0)
                    or r["common"]!=13934542848 or not r["common"]<=r["peak"]<=16<<30
                    or len(r["steps"])!=9):
                raise ValueError("wrong placement, residency or order")
            ns=[]
            digests[a]=[]
            for j,s in enumerate(r["steps"]):
                payload=(1568 if a=="static" else 1596)<<20
                if (s["step"]!=j or type(s["ns"])!=int or s["ns"]<=0 or s["payload"]!=payload
                        or (i>=0 and s["guest"]!=payload) or s["kv"]!=262144*(16+j)
                        or s["calls"]!={"static":448,"harp":2352,"group":896}[a]
                        or not all(0<=s[k]<.004 for k in ("lz_err","target_err"))
                        or len(bytes.fromhex(s["digest"]))!=32):
                    raise ValueError("invalid clock or score receipt")
                digests[a].append(s["digest"])
                ns.append(s["ns"])
            if i>=0: times[a].append(ns)
        if digests["harp"]!=digests["group"]:
            raise ValueError("grouped layout changed model outputs")
    t={a:np.asarray(v,dtype=np.float64)/1e6 for a,v in times.items()}
    ms={a:[float(np.median(v[:,0])),float(np.median(v[:,1:])),float(np.quantile(v[:,1:],.95))]
        for a,v in t.items()}
    g,h=ms["group"],ms["harp"]
    wins=int((np.median(t["group"][:,1:],1)<np.median(t["harp"][:,1:],1)).sum())
    gain=100*(1-g[1]/h[1])
    return dict(ms=ms,per_prompt_wins=wins,gain=gain,
                keep=gain>5 and g[0]<=h[0] and g[2]<=h[2] and wins>=5)
