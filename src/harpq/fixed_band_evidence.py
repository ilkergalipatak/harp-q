"""Independent integer voting, device receipt checks and adjacent set overlap."""
import numpy as np
from .qscan import check_queue


def ranks_from_votes(s):
    votes={int(page):924-r for r,page in enumerate(s)}
    if len(s)!=924 or len(votes)!=924 or min(votes)<0 or max(votes)>=3584:
        raise ValueError('bad calibration')
    def cost(b):return -sum(votes.get(8*b+j,0) for j in range(8)),b
    return np.array([8*b+j for b in sorted(range(448),key=cost)[:59] for j in range(8)],dtype='<u2')


def checked_receipt(current,rows,previous,policy):
    if policy not in ('reload','retain'):raise ValueError('unknown policy')
    if policy=='reload' or previous is None:return check_queue(current,rows)
    if (not np.array_equal(current,previous) or rows!=[[i,0,0,0,0,0] for i in range(32)]
            or any(type(z)!=int for row in rows for z in row)):
        raise ValueError('unaccounted read or changed resident set')
    return [0,0,0]


def transitions(pages):
    p=np.asarray(pages)
    if p.ndim!=3 or p.shape[2]!=472 or p.dtype.kind not in 'iu' or p.min()<0 or p.max()>=3584:
        raise ValueError('expected complete histories')
    t,l,_=p.shape
    bands=np.sort(p.astype('i4'),axis=-1).reshape(t,l,59,8);start=bands[:,:,:,0]
    if (np.any(start%8) or np.any(np.diff(start,axis=2)<=0)
            or np.any(bands!=start[:,:,:,None]+np.arange(8))):raise ValueError('invalid eight-page sets')
    used=np.zeros((t,l,448),dtype=bool);np.put_along_axis(used,start//8,True,axis=2)
    overlap=(used[1:]&used[:-1]).sum(axis=2)
    return dict(opportunities=int(overlap.size),whole_hits=int((overlap==59).sum()),shared_pages=int(overlap.sum())*8)
