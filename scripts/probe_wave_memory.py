"""One diagnostic prefill: charge actual preadv to calling TIDs; never adjust /proc/self/io."""
from collections import Counter
import ctypes as C
import json
import os
from pathlib import Path
import threading
from unittest.mock import patch
import run_packed_thin as packed
import run_thin_mistral as thin
import observe_exchange_addresses as observer
from run_rolling_ticket import observed_run


def probe():
    original=packed.history
    cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::',1)[1].lstrip('/')
    class Mall(C.Structure):
        _fields_=[(k,C.c_size_t) for k in 'arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost'.split()]
    libc=C.CDLL(None);libc.mallinfo2.restype=Mall
    def snap():
        tasks={}
        for d in Path('/proc/self/task').iterdir():
            try:
                io=dict(l.split(':') for l in (d/'io').read_text().splitlines())
                stat=(d/'stat').read_text().rsplit(') ',1)[1].split()
                tasks[int(d.name)]=[int(io['read_bytes']),int(stat[9])]
            except FileNotFoundError:continue
        ms=dict(l.split() for l in (cg/'memory.stat').read_text().splitlines())
        ev=dict(l.split() for l in (cg/'memory.events').read_text().splitlines())
        mi=libc.mallinfo2()
        return tasks,dict({k:int(ms[k]) for k in ('anon','file','pgmajfault','workingset_refault_file')},
              high=int(ev['high']),heap=mi.arena,free_heap=mi.fordblks,mmapped=mi.hblkhd)
    def history(e,b,net,state,order,ids,old,**kw):
        if old['row']!=40:return original(e,b,net,state,order,ids,old,**kw)
        disk=os.preadv;meter=thin.read_bytes;count=Counter();names={};samples=[]
        def read(fd,bufs,off):
            n=disk(fd,bufs,off)
            if len(samples)==1:
                tid=threading.get_native_id();count[tid]+=n;names[tid]=threading.current_thread().name
            return n
        def measure():
            if len(samples)==0:
                samples.append(snap());measure.start=meter();return measure.start
            n=meter()
            if len(samples)==1:
                samples.append(snap());a,x=samples[0];z,y=samples[1]
                diff=[]
                for tid,(paid,faults) in z.items():
                    p,f=a.get(tid,(0,0));dr=paid-p;df=faults-f
                    if dr or df or count[tid]:diff.append([names.get(tid,'other'),dr,count[tid],df])
                with open('memory-probe.json','x') as sink:
                    json.dump(dict(before=x,after=y,tasks=diff,guest=n-measure.start,preadv=sum(count.values()),
                        departed=len(set(a)-set(z)),new=len(set(z)-set(a))),sink,sort_keys=True)
            return n
        with patch.object(os,'preadv',read),patch.object(thin,'read_bytes',measure):
            return original(e,b,net,state,order,ids,old,**kw)
    with patch.object(packed,'history',history),patch.object(observer,'run',lambda b,_:observed_run(b,'serial')):
        observer.observe(0)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    probe()
