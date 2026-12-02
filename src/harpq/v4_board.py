"""Reject monitor gaps and other GPUs before comparing sampled memory peaks."""
from datetime import datetime
from statistics import median


def board_peak(rows,device):
    if len(rows)<4 or any(len(r)!=3 or r[1]!=device for r in rows):raise ValueError('invalid board samples')
    t=[datetime.strptime(r[0],'%Y/%m/%d %H:%M:%S.%f') for r in rows]
    b=[int(r[2]) for r in rows];dt=[(y-x).total_seconds() for x,y in zip(t,t[1:])]
    if b[0]!=0 or min(b)<0 or sum(v>0 for v in b)<3 or min(dt)<=0 or max(dt)>2:
        raise ValueError('monitor gap or absent idle/active witness')
    return dict(peak_mib=max(b),samples=len(b),median_gap_ms=1000*median(dt),max_gap_ms=1000*max(dt),
                first=rows[0][0],last=rows[-1][0])
