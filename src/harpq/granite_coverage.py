"""Per cold request, union of physically read paired expert ranges, separate from repeated bytes."""
import numpy as np
from .granite_prompt_slots import _routes
from .granite_rtn_wire import projection_bill

BASE,FULL=(sum(projection_bill(p,d)[0] for p in ('input','output')) for d in (3,4))


def request(routes,trace):
    ids=_routes(routes,64);io=np.asarray(trace)
    if io.shape!=(64,24,8,2,8) or io.dtype.kind not in 'iu':
        raise ValueError('incomplete file range evidence')
    experts=io[:,:,:,0,1]
    if not (np.array_equal(experts,io[:,:,:,1,1]) and np.array_equal(experts,np.sort(ids,axis=-1))):
        raise ValueError('unexpected physical expert or missing paired projection')
    size=io[...,5].sum(axis=-1)
    if not np.isin(size,[0,BASE,FULL-BASE,FULL]).all():raise ValueError('unknown paired extent')
    def cumulative(keys,flags):
        seen=np.zeros((64,24,32),bool)
        np.put_along_axis(seen,keys,flags,axis=2)
        return np.maximum.accumulate(seen,axis=0)
    prefix=cumulative(experts,(size==BASE)|(size==FULL))
    tail=cumulative(experts,(size==FULL-BASE)|(size==FULL))
    if not (np.array_equal(prefix,cumulative(ids,True)) and np.array_equal(tail,cumulative(ids[:,:,:2],True))):
        raise ValueError('physical union differs from required depth union')
    n=prefix.sum(axis=(1,2));k=tail.sum(axis=(1,2))
    return np.stack((n,k,n*BASE+k*(FULL-BASE),size.sum(axis=(1,2)).cumsum()),axis=-1)
