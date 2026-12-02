"""Allocation and byte accounting for the private HQRPAIR1 two-prefix study."""
import os
from hashlib import sha256
from struct import Struct

import numpy as np

from .integrity import crc32c

RECORD = Struct("<II32s32s32s")
PARENT = 327680
CHILD = 262144
PLAN_SHA = {
    "fitted": "d9ff279339a6a532db173f7bfc78f47da2467abf25e883839c65ad502ebb19ae",
    "stride": "d000aa0ddf616380a1e45544712b58dab3533e3cfb12354354ab7630036f0d62",
    "shift": "c0d35c3dcba66ab5dfbf8ca33b2a9fb0e1920b409044922896657a18eeed559f",
    "up": "4e9d4746ebc8fe671ecac740c146006233416540929c834a72fe10fdeb8b0c12",
    "gate": "ac51ee1565d412b9350b1905ae482e3da4f38167e3b9dca17832e1e60cb540d3",
    "paired": "1c62df20a2241d9c53801a8a9324b33ae683c3b546f8589d7c5d6892087d8f2b",
    "checker": "dc75b970c8bfbc18af96b49931c7226f062f68b83576d26c89e59509c0856a43",
}


def checked_plan(name, raw):
    if sha256(raw).hexdigest() != PLAN_SHA.get(name):
        raise ValueError("wrong frozen packet placement")
    return raw


def seal_pair(parent, child, *, crc=crc32c):
    if len(parent) != PARENT or len(child) != CHILD:
        raise ValueError("wrong paired Q4 packet size")
    h = sha256(parent).digest()
    return RECORD.pack(crc(parent), crc(child), h, sha256(child).digest(), h)


def read_pair(parent_fd, child_fd, pair, record, *, crc=crc32c):
    """Use a record from the authenticated index. None means no child I/O."""
    if type(pair) != int or not 0 <= pair < 3584 or len(record) != RECORD.size:
        raise ValueError("invalid pair or index")
    pc, cc, ph, ch, ancestor = RECORD.unpack(record)
    parent = os.pread(parent_fd, PARENT, pair*PARENT)
    if len(parent) != PARENT or ph != ancestor or sha256(parent).digest() != ph or crc(parent) != pc:
        raise ValueError("invalid mandatory parent")
    if child_fd is None:
        return parent, None
    child = os.pread(child_fd, CHILD, pair*CHILD)
    if len(child) != CHILD or sha256(child).digest() != ch or crc(child) != cc:
        raise ValueError("invalid requested child")
    return parent, child

def centers(frequencies):
    h = np.asarray(frequencies)
    if h.shape != (32,2,16) or h.dtype.kind not in "iu" or np.any(h < 0):
        raise ValueError("expected nonnegative native nibble counts")
    h = h.astype("f8").reshape(32,2,4,4)
    n = h.sum(axis=-1)
    return np.divide(h@np.arange(4), n, out=np.full(n.shape,1.5), where=n>0).astype("<f4")


def purchase(product_error):
    x = np.asarray(product_error,dtype="f8")
    if x.shape != (32,112) or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("expected one finite nonnegative error per pair")
    fitted = np.zeros(x.shape,dtype=bool)
    stride = np.zeros_like(fitted)
    for i in range(32):
        n = 59+i%2
        fitted[i,np.argsort(-x[i],kind="stable")[:n]] = True
        stride[i,np.arange(n)*112//n] = True
    return dict(fit=fitted,stride=stride,shift=np.roll(fitted,56,axis=1))


def receipt(mask,records):
    m = np.asarray(mask)
    if m.shape != (32,112) or m.dtype != np.bool_:
        raise ValueError("expected a per-layer pair mask")
    expected = [[i,112*327680,np.flatnonzero(r).tolist(),int(r.sum())*262144] for i,r in enumerate(m)]
    if records != expected:
        raise ValueError("reader did not consume the ordered, authorized extents")
    return 3584*327680, int(m.sum())*262144


def quality(rows):
    required = {"fitted","stride","shift","previous","external","mid","base","full","q4"}
    if set(rows) != required:
        raise ValueError("missing or unknown comparison arm")
    x = {k:np.asarray(v,dtype="f8") for k,v in rows.items()}
    if any(v.shape != (64,) or not np.isfinite(v).all() or v.min() < 0 for v in x.values()):
        raise ValueError("invalid per-history NLL")
    x = {k:v[1::2] for k,v in x.items()}
    ix = np.random.default_rng(620732).integers(32,size=(10000,32))
    def effect(control):
        d = x["fitted"]-x[control]
        pct = lambda z: float(100*np.expm1(z))
        return dict(point_pct=pct(d.mean()),upper_pct=pct(np.quantile(d[ix].mean(1),.95)),
                    halves=[pct(a.mean()) for a in np.split(d,2)])
    effects = {k:effect(k) for k in sorted(required-{"fitted"})}
    def worst(k):
        return max(effects[k]["upper_pct"],*effects[k]["halves"])
    return {"pass":all(worst(k)<0 for k in ("stride","shift","previous")) and worst("external")<=1,
            "ppl":{k:float(np.exp(v.mean())) for k,v in x.items()},"effects":effects}


def role_plans():
    """Identical debit including metadata: 3,807 of the 7,168 role extents."""
    plans = {name:np.zeros((32,112,2),bool) for name in ("up","gate","checker","paired")}
    groups = np.arange(112)
    for i in range(32):
        extra = 7 if i<31 else 6
        premium = groups[:extra]*112//extra
        for name,k in (("up",1),("gate",0),("checker",(groups+i)%2)):
            plans[name][i,groups,k] = True
            plans[name][i,premium,:] = True
        n = 59+i%2
        plans["paired"][i,groups[:n]*112//n,:] = True
    last = np.flatnonzero(plans["paired"][-1,:,0])[-1]
    plans["paired"][-1,last,0] = False
    return plans


def confirm(candidate,reference,*,seed=620734):
    a,b = [np.asarray(z,dtype="f8") for z in (candidate,reference)]
    if any(z.shape!=(4,64) or not np.isfinite(z).all() or z.min()<0 for z in (a,b)):
        raise ValueError("expected four finite, nonnegative 64-window batches")
    d = (a-b).T.ravel()
    draws = np.random.default_rng(seed).integers(256,size=(10000,256))
    pct = lambda x:float(100*np.expm1(x))
    halves = [pct(v.mean()) for v in np.split(d,2)]
    upper = pct(np.quantile(d[draws].mean(1),.95))
    return {"point_pct":pct(d.mean()),"upper_pct":upper,"halves":halves,
            "ppl":float(np.exp(a.mean())),"reference_ppl":float(np.exp(b.mean())),
            "pass":max(upper,*halves)<=1.}
