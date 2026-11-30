"""Exact read geometry in a concatenation of a projection's original stage files."""
from hashlib import sha256
from os import link
from tempfile import NamedTemporaryFile
import numpy as np
from .granite_progressive import name_for
from .granite_rtn_wire import projection_bill


def span(part,prior,depth):
    """Return file offset, read bytes, H2D bytes and legacy stage-read count."""
    if prior not in (0,1,2) or (prior and depth<3):
        raise ValueError("invalid tier or resident prefix")
    file,h2d=projection_bill(part,depth)
    off,hbase=projection_bill(part,3) if prior else (0,0)
    return off,file-off,h2d-(hbase if prior==1 else 0),depth-(3 if prior else 0)


def check_ranges(trace,layout,observed):
    """Compare counters at the open/pread sites with the routed fetches for a token."""
    rows=np.asarray(trace)
    if layout not in ("stages","extents") or rows.ndim!=2 or rows.shape[1]!=8:
        raise ValueError("invalid range trace")
    part,depth,actual,file,h2d,tier=rows[:,2:].T
    if (not np.array_equal(depth,actual) or not np.isin(depth,[3,4]).all()
            or not np.isin(tier,[0,1,2]).all() or not np.isin(part,[0,1]).all()):
        raise ValueError("unexpected projection/depth/tier")
    counts=offsets=0
    for p,name in enumerate(("input","output")):
        for t in range(3):
            for d in (3,4):
                mask=(part==p)&(tier==t)&(depth==d)
                off,n,h,stages=span(name,t,d);m=int(mask.sum())
                if not np.all((file[mask]==n)&(h2d[mask]==h)):raise ValueError("changed byte bill")
                counts+=m*(stages if layout=="stages" else int(n>0))
                if n and layout=="extents":offsets+=off*m
    if list(observed)!=[counts,counts,int(file.sum()),offsets]:raise ValueError("physical call ledger differs")


def verify_study_order(rows,*,qualify_only=False):
    end=0;seen=set()
    for group,a,b in rows:
        if group in seen or not 0<a<b or a<end:raise ValueError("overlap, wrong order or reused scope")
        seen.add(group);end=b
    if len(seen)!=(8 if qualify_only else 24):raise ValueError("incomplete two-budget study")
    return len(seen)


def bundle(source,dest,layer,expert,part,pins):
    """Emit an immutable derived extent only after all four original images verify."""
    if len(pins)!=4:raise ValueError("expected four stage digests")
    name=name_for(layer,expert,part)
    digest=sha256();size=0
    with NamedTemporaryFile(dir=dest.parent) as tmp:
        for s,pin in enumerate(pins):
            end=projection_bill(part,s+1)[0]
            with (source/f"{name}.{s}").open("rb") as f:image=f.read(end-size+1)
            if len(image)!=end-size or sha256(image).hexdigest()!=pin:
                raise ValueError(f"stage length or digest: {name}.{s}")
            tmp.write(image);digest.update(image);size=end
        tmp.flush();link(tmp.name,dest)  # publish without replacing another extent
    return digest.hexdigest()
