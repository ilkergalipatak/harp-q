"""Opt-in CUPTI clocks for warm selections 3..5; no synchronization inside a projection."""
import ctypes as C
import json
from pathlib import Path
import struct
from time import perf_counter_ns
from harpq.integrity import sha256_file

ADAPTER="fc5470f8602fd8d60cb53793f4f165449e48094b5be248b0b5c0f12be686d972"
CALLEE="76dcad94420820ea9aee9094c346cc34c6cb1ff630cef9b14e04db298a86305d"
ROW=struct.Struct("=QQQIIII")
TARGET=(3,4,5)


class WarmCapture:
    def __init__(self,path):
        if sha256_file(path)!=ADAPTER:raise ValueError("different activity adapter")
        self.lib=C.CDLL(str(path))
        self.lib.hq_span_begin.argtypes=[]
        self.lib.hq_span_end.argtypes=[C.POINTER(C.c_void_p),C.POINTER(C.c_size_t)]
        cu={line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
            if "/libcupti.so." in line}
        if len(cu)!=1 or sha256_file(Path(cu.pop()))!=CALLEE:
            raise ValueError("different loaded CUPTI version")
        self.steps=[];self.device=None;self.batch=None;self.engine=None

    def before(self,i,engine):
        if i==2:
            self.engine=engine
            if rc:=self.lib.hq_span_begin():raise RuntimeError(f"CUPTI enable failed: {rc}")
        if i not in TARGET:return
        self.batch=[]; self.original=engine.scheduled_linear
        def timed(name,x,arm):
            key=engine.mapping[name];n=len(engine.host_calls)
            a=perf_counter_ns();y=self.original(name,x,arm);b=perf_counter_ns()
            if len(engine.host_calls)==n:
                self.batch.append([key,"submit",a,b])
            else:
                # Recorded at the real operation boundaries, not inferred from wrapper return.
                k,_,_,copy,dot,_=engine.host_calls[-1]
                t=engine.warm_dot_start
                if k!=key or not a<=t<=t+copy+dot<=b:raise ValueError("invalid host boundaries")
                self.batch.extend(([key,"input",t,t+copy],[key,"dot",t+copy,t+copy+dot],
                                   [key,"return",t+copy+dot,t+sum(engine.host_calls[-1][3:])]))
            return y
        engine.warm_dot_start=0
        engine.scheduled_linear=timed

    def after(self,i,t0,t1):
        if i in TARGET:
            self.engine.scheduled_linear=self.original
            del self.engine.warm_dot_start
            self.steps.append(dict(i=i,start=t0,end=t1,host=self.batch))
        if i==TARGET[-1]:
            p=C.c_void_p();n=C.c_size_t()
            rc=self.lib.hq_span_end(C.byref(p),C.byref(n))
            if rc or not 0<n.value<=32768:raise RuntimeError(f"CUPTI incomplete: {rc} ({n.value})")
            self.device=list(ROW.iter_unpack(C.string_at(p,n.value*ROW.size)))

    def save(self,path):
        if len(self.steps)!=len(TARGET) or not self.device:raise ValueError("incomplete warm capture")
        with path.open("x") as f:
            json.dump(dict(adapter=ADAPTER,cupti=CALLEE,steps=self.steps,device=self.device),f,
                      separators=(",",":"))
