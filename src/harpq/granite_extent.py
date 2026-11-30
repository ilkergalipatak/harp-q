"""Exact read geometry in a concatenation of a projection's original stage files."""
from hashlib import sha256
from os import link
from tempfile import NamedTemporaryFile
from .granite_progressive import name_for
from .granite_rtn_wire import projection_bill


def span(part,prior,depth):
    """Return file offset, read bytes, H2D bytes and legacy stage-read count."""
    if prior not in (0,1,2) or (prior and depth<3):
        raise ValueError("invalid tier or resident prefix")
    file,h2d=projection_bill(part,depth)
    off,hbase=projection_bill(part,3) if prior else (0,0)
    return off,file-off,h2d-(hbase if prior==1 else 0),depth-(3 if prior else 0)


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
