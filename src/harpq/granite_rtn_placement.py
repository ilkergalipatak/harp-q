"""Cross-fitted, lazy, disjoint-tier residency forecast. No weight I/O or timing."""
import numpy as np
from .granite_rtn_wire import projection_bill
from .granite_selected import _routes


def expert_transfer(part, depth, prior):
    """Extent-layout file/H2D charge; cache slots contain W6 parents only."""
    if depth not in (3,4) or prior not in (0,1,2):raise ValueError('invalid cached expert receipt')
    file,h2d=projection_bill(part,depth);base_file,base_h2d=projection_bill(part,3)
    return file-base_file*(prior!=0),h2d-base_h2d*(prior==1)


def counts(trace):
    x=_routes(trace)
    if x.ndim!=4 or min(x.shape[:3])<1:raise ValueError("expected window, time, layer, gate rank")
    layers=x.shape[2]
    key=x.astype("i4")+32*np.arange(layers)[None,None,:,None]
    return np.stack([np.bincount(row.ravel(),minlength=layers*32).reshape(layers,32) for row in key])


def ordering(trace):
    freq=counts(trace).sum(axis=0)
    # Stable sort preserves ascending expert ID at equal frequency.
    return np.argsort(-freq,axis=1,kind="stable")


def replay(trace,priority,gpu_slots,ram_slots):
    cnt=counts(trace);windows,layers,_=cnt.shape;priority=np.asarray(priority)
    if (not all(type(v)==int and v>=0 for v in (gpu_slots,ram_slots)) or gpu_slots+ram_slots>32
            or priority.shape!=(layers,32) or not np.issubdtype(priority.dtype,np.integer)
            or not np.all(np.sort(priority,axis=1)==np.arange(32))):raise ValueError("invalid disjoint placements")
    # At a fixed location, exactly the first use costs a miss in every cold window.
    ranked=np.take_along_axis(cnt,priority[None,:,:],axis=2)
    def stats(a):return int(np.maximum(a-1,0).sum()),int((a>0).sum(axis=(1,2)).max())
    gh,gp=stats(ranked[:,:,:gpu_slots]);rh,rp=stats(ranked[:,:,gpu_slots:gpu_slots+ram_slots])
    base,high=[sum((np.asarray(projection_bill(p,d)) for p in ("input","output"))) for d in (3,4)]
    n=int(cnt.sum());n_high=n//4
    file,h2d=base*n+(high-base)*n_high
    return dict(requests=n,gpu_hits=gh,ram_hits=rh,file=int(file-(gh+rh)*base[0]),
                h2d=int(h2d-gh*base[1]),gpu_peak=int(gp*base[1]),ram_peak=int(rp*base[1]),
                gpu_budget=int(layers*gpu_slots*base[1]),ram_budget=int(layers*ram_slots*base[1]))
