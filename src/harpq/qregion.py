"""One immutable residual file per cache, cold reset at every request boundary."""
from dataclasses import dataclass
import mmap
import numpy as np

MODES=("scan","seqcache","demand")


@dataclass
class Plan:
    band:int
    spans:list
    hits:int
    add:np.ndarray


class RegionState:
    def __init__(self,mode,capacity,*,total=3584,width=16,stripe=16):
        if (mode not in MODES or not 0<capacity<=total or width<1 or stripe<1 or
                total%width or capacity%width):raise ValueError("invalid region budget")
        self.mode,self.total,self.width,self.stripe=mode,total,width,stripe
        self.cap=capacity//width
        self.resident=np.zeros(total//width,dtype=bool)
        self.reset()

    def reset(self):
        self.band=None;self.resident.fill(False)

    def plan(self,ids):
        ids=np.asarray(ids)
        if (ids.ndim!=1 or not ids.size or ids.dtype.kind not in "iu" or ids[0]<0
                or ids[-1]>=self.total or np.any(ids[1:]<=ids[:-1])):
            raise ValueError("expected sorted unique pages")
        regions=ids.astype(np.intp,copy=False)//self.width
        freq=np.bincount(regions,minlength=len(self.resident))
        band=self.band
        if band is None:
            prefix=np.r_[0,freq.cumsum()]
            band=int((prefix[self.cap:]-prefix[:-self.cap]).argmax())
        miss=~self.resident
        if self.mode=="demand":miss=miss & (freq!=0)
        add=np.flatnonzero(miss[band:band+self.cap])+band if self.mode!="scan" else np.array([],dtype=int)
        edges=np.flatnonzero(np.diff(np.r_[False,miss,False])).reshape(-1,2)
        spans=[(lo,min(lo+self.stripe,int(hi))) for start,hi in edges for lo in range(int(start),int(hi),self.stripe)]
        return Plan(band,spans,int(freq[self.resident].sum()),add)

    def commit(self,p):
        self.band=p.band;self.resident[p.add]=True


class RegionCache:
    def __init__(self,state,reader,verify):
        self.s,self.reader,self.verify=state,reader,verify
        self.data=np.empty((state.cap*state.width,4096),dtype="u1")
        self.data.fill(0)  # Touch the same reservation even in the no-retention control.
        self.trusted=np.zeros(state.total,dtype=bool)
        self.scratch=mmap.mmap(-1,state.stripe*state.width*4096)

    def __enter__(self):return self
    def __exit__(self,*exc):self.scratch.close()

    def reset(self):
        self.s.reset();self.trusted.fill(False)

    def fetch(self,ids,out):
        s=self.s;p=s.plan(ids);width=s.width
        if out.shape!=(len(ids),4096) or out.dtype!=np.uint8:raise ValueError("invalid destination")
        band=p.band*width;stop=(p.band+s.cap)*width
        old=s.resident[ids//width]
        if old.any():out[old]=self.data[ids[old]-band]
        bill=0
        try:
            for lo,hi in p.spans:
                a,b=lo*width,hi*width
                buf=memoryview(self.scratch)[:(b-a)*4096]
                try:
                    if self.reader(a*4096,buf)!=len(buf):raise OSError("short region read")
                    src=np.frombuffer(buf,np.uint8).reshape(-1,4096)
                    left,right=ids.searchsorted([a,b])
                    if left<right:out[left:right]=src[ids[left:right]-a]
                    c,d=max(a,band),min(b,stop)
                    if s.mode!="scan" and c<d:self.data[c-band:d-band]=src[c-a:d-a]
                    bill+=len(buf)
                    del src
                finally:buf.release()
            need=~self.trusted[ids]
            for ix in np.flatnonzero(need):self.verify(int(ids[ix]),out[ix].tobytes())
            s.commit(p)
            self.trusted[ids]=s.resident[ids//width]
            return dict(file=bill,calls=len(p.spans),hits=p.hits,checked=int(need.sum()),
                        kept=int(s.resident.sum())*width,band=p.band)
        except Exception:
            self.reset()
            raise
