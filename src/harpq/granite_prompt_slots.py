"""Price a single post-prompt change of retained W6 experts (no model execution)."""
import numpy as np
from .granite_native_cache import slot_map
from .granite_rtn_wire import projection_bill


def _routes(rows,n):
    x=np.asarray(rows)
    if (x.shape!=(n,24,8) or not np.issubdtype(x.dtype,np.integer) or
            x.min()<0 or x.max()>=32 or (np.diff(np.sort(x.astype("i8"),axis=-1))==0).any()):
        raise ValueError("expected ordered distinct top-eight experts in every layer")
    return x


def _tiers(order,width):
    return np.frombuffer(slot_map(order,True,width=width),"u1").reshape(24,32)


def _count_slots(rows,order,width):
    counts=np.stack([np.bincount(layer.ravel().astype("i8"),minlength=32)
                     for layer in rows.transpose(1,0,2)])
    rank=np.argsort(order,axis=1)
    return _tiers(np.lexsort((rank,-counts),axis=1),width)


def prompt_slots(prefix,order,width):
    _tiers(order,width)  # validate the frozen tie-breaker before ranking
    return _count_slots(_routes(prefix,16),order,width)


def bill(routes,order,width,policy):
    """Chronological paired reads, guest expert file and expert H2D bytes."""
    x=_routes(routes,64)
    dest=_tiers(order,width);held=np.zeros_like(dest)
    if policy not in ("fixed","prompt","optimistic"):raise ValueError("unknown placement")
    # Every layer selects six W6 and two W8 experts. W8 tails never persist.
    full6,full8=(np.sum([projection_bill(p,d) for p in ("input","output")],axis=0)
                 for d in (3,4))
    cold_file,cold_h2d=(6*full6+2*full8)*24
    out=[]
    for t,ids in enumerate(x):
        if t==16 and policy!="fixed":
            dest=(prompt_slots(x[:t],order,width) if policy=="prompt" else
                  _count_slots(x[t:],order,width))
            held=np.where(held==dest,held,0) if policy=="prompt" else dest.copy()
        prior=np.take_along_axis(held,ids,axis=1)
        calls=24*8-np.count_nonzero(prior[:,2:])
        out.append((calls,cold_file-np.count_nonzero(prior)*full6[0],
                    cold_h2d-np.count_nonzero(prior==1)*full6[1]))
        np.put_along_axis(held,ids,np.take_along_axis(dest,ids,axis=1),axis=1)
    return np.asarray(out,dtype="i8")


def passes(old,new):
    old,new=map(np.asarray,(old,new))
    if any(x.shape!=(8,3) or not np.issubdtype(x.dtype,np.integer) or x.min()<=0
           for x in (old,new)):raise ValueError("need eight positive request bills")
    f,h=old.sum(axis=0)[1:];nf,nh=new.sum(axis=0)[1:]
    return bool(100*nf<=95*f and nh<=h and (new[:,1]<old[:,1]).sum()>=6)
