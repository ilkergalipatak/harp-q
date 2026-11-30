"""An opt-in first-read experiment; never opens a second model frame."""
from concurrent.futures import wait
from functools import partial
from hashlib import sha256
from time import perf_counter_ns
from .k_anchor import header_digests
from .k_witness import WitnessReader

SLAB=2<<20


def timed_update(ctx,view):
    start=perf_counter_ns()
    ctx.update(view)
    return start,perf_counter_ns()


def _intersection(read,workers):
    # Union of two CPU hash intervals intersecting this blocking host read.
    lo,hi=read
    covered=0
    for a,b in sorted(workers):
        covered+=max(0,min(b,hi)-max(a,lo))
        lo=max(lo,b)
    return covered


def stream_hashes(stream,raw,size,pool,overlap,*,slab=SLAB,update=timed_update):
    if slab<=0 or slab%4096 or len(raw)%4096 or not 0<size<=len(raw)-4096:
        raise ValueError("unaligned or invalid K frame")
    body,frame=sha256(),sha256()
    pending=[];reads=hidden=n=0
    try:
        for at in range(0,len(raw),slab):
            stop=min(at+slab,len(raw))
            if not overlap:wait(pending)
            a=perf_counter_ns()
            if stream.readinto(raw[at:stop])!=stop-at:raise ValueError("short aligned slab read")
            b=perf_counter_ns()
            # Publish the next hash updates only after their predecessors completed, even
            # though the next read wrote safely into a disjoint part of the same workspace.
            spans=[job.result() for job in pending]
            hidden+=_intersection((a,b),spans);reads+=b-a;n+=1
            pending=[pool.submit(update,frame,raw[at:stop])]
            pending.append(pool.submit(update,body,raw[max(at,4096):min(stop,4096+size)]))
        for job in pending:job.result()
    finally:
        wait(pending)
    return body.digest(),frame.digest(),n,reads,hidden


def slab_reader(mode):
    if mode not in ("paced","overlap"):raise ValueError("unknown slab mode")

    class SlabReader(WitnessReader):
        frames=first_bytes=slabs=read_ns=overlap_ns=0

        def _read_frame(self,stream,name,i,size,raw):
            if (name,i) in self.records:
                return super()._read_frame(stream,name,i,size,raw)
            proof=stream_hashes(stream,raw,size,self.pool,mode=="overlap")
            return partial(self._finish,proof)

        def _finish(self,proof,name,i,size,raw,parent):
            body_sha,digest,n,reads,hidden=proof;m=self.index[name]
            body=bytes(raw[4096:4096+size])
            h=header_digests(name,m["kind"],*m["shape"],i,size,parent,body_sha,self.checksum(body))
            result=self.accept(m,i,size,raw,body,h,digest)
            if name in self.eligible:
                self._remember((name,i),self._binding(name,i,size,raw,parent),digest,raw)
            self.frames+=1;self.first_bytes+=len(raw);self.slabs+=n
            self.read_ns+=reads;self.overlap_ns+=hidden
            return result

        def auth_receipt(self):
            return dict(mode=mode,frames=self.frames,bytes=self.first_bytes,**self.stats())

        def slab_receipt(self):
            return dict(size=SLAB,slabs=self.slabs,read_ns=self.read_ns,overlap_ns=self.overlap_ns)

    return SlabReader
