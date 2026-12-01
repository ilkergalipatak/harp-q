"""Nanosecond accounting: the CUDA event clock is concurrent, not additive."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns

PHASES=("fence","setup","read","gather","auth","submit","dma_event")

def account(rows,wall):
    if type(wall)!=int or wall<=0 or len(rows)!=32:raise ValueError("incomplete scan clock")
    totals=dict.fromkeys(PHASES,0)
    for i,row in enumerate(rows):
        if len(row)!=len(PHASES)+1 or row[0]!=i or any(type(v)!=int or v<0 for v in row):
            raise ValueError("invalid layer spans")
        for k,v in zip(PHASES,row[1:],strict=True):totals[k]+=v
    rest=wall-sum(totals[k] for k in PHASES[:-1])
    if rest<0:raise ValueError("overlapping CPU spans")
    return dict(**totals,other_wall=rest)

def check_queue(choices,rows,*,resident_previous=None):
    import numpy as np
    if choices.shape!=(32,472) or len(rows)!=32:raise ValueError("incomplete queue trace")
    v=np.sort(choices.astype("i8"),axis=1);gaps=np.diff(v,axis=1)
    if v.min()<0 or v.max()>=3584 or (gaps<=0).any():raise ValueError("invalid selected pages")
    extents=1+np.count_nonzero(gaps!=1,axis=1)
    hits=np.zeros(32,dtype=bool)
    if resident_previous is not None:
        # Only valid for adjacent positions of one layer with a single verified base acquisition.
        if resident_previous.shape!=choices.shape:raise ValueError("wrong preceding bundle shape")
        hits=np.all(v==np.sort(resident_previous,axis=1),axis=1)
    for i,(e,row) in enumerate(zip(extents,rows,strict=True)):
        if len(row)!=6 or any(type(z)!=int for z in row):raise ValueError("invalid queue counters")
        layer,calls,sub,pk,n,cqe=row
        if hits[i]:
            if row!=[i,0,0,0,0,0]:raise ValueError("hit claimed extra I/O")
            continue
        if (layer!=i or calls!=e or cqe!=calls or n!=472*4096 or not 1<=pk<=min(e,64)
                or not (e+pk-1)//pk<=sub<=e):raise ValueError("unaccounted read or impossible depth")
    size=int((~hits).sum())*472*4096
    return [size,size,int(extents[~hits].sum())]

class OneAhead:
    """One scratch buffer; caller may resubmit only after consuming/copying its data."""
    def __init__(self,buf,read):
        self.buf=buf;self.read=read;self.pending=None
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="hqscan")

    def _read(self,fd):
        start=perf_counter_ns();n=self.read(fd,self.buf);end=perf_counter_ns()
        if n!=len(self.buf):raise OSError("short residual read")
        return n,start,end

    def schedule(self,name,fd,*,resident,parents_ok):
        if self.pending is not None:raise ValueError("scan scratch already owned")
        if not (resident and parents_ok):return False
        self.pending=(name,fd,self.pool.submit(self._read,fd));return True

    def consume(self,name,fd):
        if self.pending is None:return self._read(fd)[0],None
        if self.pending[:2]!=(name,fd):raise ValueError("wrong scheduled projection")
        future=self.pending[2];before=perf_counter_ns()
        try:n,start,end=future.result()
        finally:self.pending=None
        after=perf_counter_ns()
        return n,[end-start,max(0,end-max(before,start)),after-before]

    def close(self):
        self.pool.shutdown(wait=True);self.pending=None

    def __enter__(self):return self
    def __exit__(self,*_):self.close()

def layout_screen(seq,hot,pages,capacity):
    """Price physical page permutations and causal caches; no timing model."""
    import numpy as np
    from .qcompact import extent_floor
    if (seq.ndim!=2 or seq.dtype.kind not in "ui" or not seq.size or hot.ndim!=1 or hot.dtype.kind not in "ui"
            or not 0<capacity<=min(seq.shape[1],len(hot)) or not 1<=pages<=3584
            or hot.min()<0 or hot.max()>=pages or len(np.unique(hot))!=len(hot)
            or seq.min()<0 or seq.max()>=pages or np.any(np.diff(np.sort(seq.astype("i8"),axis=1))==0)):
        raise ValueError("invalid layout screen")
    wanted=np.zeros(pages,bool);wanted[hot]=True
    inverse=np.argsort(np.r_[np.flatnonzero(wanted),np.flatnonzero(~wanted)])
    keep=set(hot[:capacity]);recent=set();fixed=set()
    out={k:[] for k in ("old","new","recent","static")}
    for ids in seq:
        out["old"].append(extent_floor(ids));out["new"].append(extent_floor(inverse[ids]))
        now=set(ids)
        for key,cached in (("recent",recent),("static",fixed)):
            missing=np.array(sorted(now-cached),dtype="i8")
            out[key].append((len(missing),1+np.count_nonzero(np.diff(missing)!=1) if missing.size else 0))
        recent=set(ids[:capacity]);fixed|=keep&now
    return {k:np.array(v) for k,v in out.items()}
