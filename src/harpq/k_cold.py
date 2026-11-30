"""Optional full first-read authentication: same on-disk contract and warm witness semantics."""
from concurrent.futures import wait
from time import perf_counter_ns
from .k_anchor import header_digests
from .k_witness import WitnessReader,_hash


class ConcurrentReader(WitnessReader):
    def first(self,name,i,size,raw,parent):
        m=self.index[name]
        jobs=[self.pool.submit(self._frame_sha,raw)]
        try:
            body=bytes(raw[4096:4096+size])
            jobs.append(self.pool.submit(_hash,body))
            crc=self.checksum(body)
            h=header_digests(name,m["kind"],*m["shape"],i,size,parent,jobs[1].result(),crc)
            return self.accept(m,i,size,raw,body,h,jobs[0].result())
        finally:
            # Even on CRC or digest failure a future must not outlive the aligned read slot.
            wait(jobs)


def counted_reader(mode):
    """Same counter in both experimental arms; failed frames never count as authenticated."""
    if mode not in ("serial","parallel"):raise ValueError("unknown first-read verifier")
    class Counted(ConcurrentReader if mode=="parallel" else WitnessReader):
        frames=first_bytes=0
        def first(self,name,i,size,raw,parent):
            value=super().first(name,i,size,raw,parent)
            self.frames+=1;self.first_bytes+=len(raw)
            return value
        def auth_receipt(self):
            return dict(mode=mode,frames=self.frames,bytes=self.first_bytes,**self.stats())
    return Counted


class ProfileReader(WitnessReader):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.report=dict(first=[],reads=[],chunks=[])

    def first(self,name,i,size,raw,parent):
        if self.report is None:return super().first(name,i,size,raw,parent)
        m=self.index[name];start=perf_counter_ns()
        body=bytes(raw[4096:4096+size]);copy=perf_counter_ns()
        body_hash=_hash(body);sha=perf_counter_ns()
        crc=self.checksum(body);checked=perf_counter_ns()
        h=header_digests(name,m["kind"],*m["shape"],i,size,parent,body_hash,crc);header=perf_counter_ns()
        digest=self._frame_sha(raw);hashed=perf_counter_ns()
        result=self.accept(m,i,size,raw,body,h,digest);end=perf_counter_ns()
        self.report["first"].append([name,i,size,copy-start,sha-copy,checked-sha,header-checked,hashed-header,end-hashed])
        return result

    def _chunks(self,raw):
        if self.report is None:return super()._chunks(raw)
        start=perf_counter_ns();v=super()._chunks(raw)
        self.report["chunks"].append([len(raw),len(v),perf_counter_ns()-start])
        return v

    def load(self,*args,**kwargs):
        if self.report is not None:
            kwargs["span"]=lambda *v:self.report["reads"].append(list(v))
        return super().load(*args,**kwargs)

    def finish(self):
        result,self.report=self.report,None
        return result
