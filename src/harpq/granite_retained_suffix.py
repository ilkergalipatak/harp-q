"""Account a demand-only host W8 suffix; its immutable W6 parent must still be present."""
import numpy as np
from .granite_prompt_slots import _routes,_tiers
from .granite_rtn_wire import projection_bill


def _prefix(depth):
    return np.sum([projection_bill(part,depth) for part in ('input','output')],axis=0)


def charge():
    f6,h6=_prefix(3);f8,_=_prefix(4)
    return int(h6),int(2*(f8-f6+4096)+4095)


def suffix_bill(routes,order,width,*,oracle=False):
    x=_routes(routes,64);dest=_tiers(order,width).copy();ranks=np.asarray(order)
    donor,used=charge()
    if used>donor:raise ValueError('suffix records exceed donor capacity')
    layer=np.arange(24)
    dest[layer,ranks[:,3*width-1]]=0
    eligible=np.zeros_like(dest,dtype=bool)
    np.put_along_axis(eligible,ranks[:,:2],True,axis=1)
    return layout_steps(x,dest,eligible,oracle_ranks=ranks if oracle else None)


def layout_steps(routes,dest,eligible,*,oracle_ranks=None):
    x=_routes(routes,64)
    if (dest.shape!=(24,32) or not np.isin(dest,(0,1,2)).all() or eligible.shape!=dest.shape
            or eligible.dtype!=bool or (eligible & (dest==0)).any()):raise ValueError('invalid parent map')
    ready=np.zeros_like(dest);tails=np.zeros_like(eligible);eligible=eligible.copy()
    f6,h6=_prefix(3);f8,h8=_prefix(4);ft,ht=f8-f6,h8-h6
    cold=(8*f6+2*ft)*24,(8*h6+2*ht)*24
    out=[]
    for t,ids in enumerate(x):
        if oracle_ranks is not None and t==16:
            counts=np.stack([np.bincount(rows.ravel(),minlength=32) for rows in x[16:,:,:2].transpose(1,0,2)])
            keys=np.where(dest!=0,-counts,1)
            order2=np.lexsort((np.argsort(oracle_ranks,axis=1),keys),axis=1)
            eligible.fill(False);np.put_along_axis(eligible,order2[:,:2],True,axis=1)
            ready=dest.copy();tails=eligible.copy()
        prior=np.take_along_axis(ready,ids,axis=1)
        hit=np.take_along_axis(tails,ids[:,:2],axis=1)
        if np.any(hit & (prior[:,:2]==0)):raise ValueError('orphan suffix hit')
        saved=np.count_nonzero(hit)
        out.append([192-np.count_nonzero(prior[:,2:])-saved,
                    cold[0]-np.count_nonzero(prior)*f6-saved*ft,
                    cold[1]-np.count_nonzero(prior==1)*h6])
        np.put_along_axis(ready,ids,np.take_along_axis(dest,ids,axis=1),axis=1)
        np.put_along_axis(tails,ids[:,:2],np.take_along_axis(eligible,ids[:,:2],axis=1),axis=1)
    return np.asarray(out,dtype='i8')
