"""Observe the actual warm graph. Terminal release probes run only after the last oracle."""
from collections import Counter
from contextlib import ExitStack
import ctypes as C
import json
import os
from pathlib import Path
from unittest.mock import patch

from warm_ownership import interior


class Done(Exception):
    pass


class Alloc(C.Structure):
    _fields_ = [(k,C.c_size_t) for k in
                'arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost'.split()]


def run(out):
    import run_cold_loan
    import run_packed_thin as packed
    libc = C.CDLL('libc.so.6', use_errno=True)
    libc.mallinfo2.restype = Alloc
    libc.mincore.argtypes = (C.c_void_p,C.c_size_t,C.POINTER(C.c_ubyte))
    libc.malloc_trim.argtypes = (C.c_size_t,)
    ptr = C.pythonapi.PyBytes_AsString
    ptr.argtypes = (C.py_object,); ptr.restype = C.c_void_p
    page = os.sysconf('SC_PAGE_SIZE')
    cg = Path('/sys/fs/cgroup')/next(l[3:] for l in Path('/proc/self/cgroup').read_text().splitlines()
                                     if l.startswith('0::')).lstrip('/')
    def resident(cache):
        bounds = interior([(ptr(x),len(x)) for x in cache.values()],page)
        total = present = 0
        for addr,n in bounds:
            vec = (C.c_ubyte * (n//page))()
            if libc.mincore(addr,n,vec):
                raise OSError(C.get_errno(),'mincore failed for live cache')
            total += n; present += page*sum(i & 1 for i in vec)
        return [present,total]
    previous = packed.history
    def warm(e,b,net,state,order,ids,old,**kwargs):
        assert old['warm'] and old['row']==4 and not b.ram.values and not b.cache.values
        counts = Counter(); sizes = Counter(); prefill = True
        read = e.bank.read
        def watched(k,row):
            x=read(k,row)
            if prefill:
                key=f'{k}:{type(x).__name__}'; counts[key]+=1; sizes[key]+=memoryview(x).nbytes
            return x
        def sample(label,**extra):
            cache=b.ram.values
            assert all(type(x) is bytes and len(x)==b.ram.plan[n] for n,x in cache.items())
            assert len({id(x) for x in cache.values()})==len(cache) and sum(map(len,cache.values()))==b.ram.bytes
            alloc=libc.mallinfo2()
            st={k:int(v.split()[0])*1024 for k,v in (s.split(':',1) for s in Path('/proc/self/status').read_text().splitlines())
                if k in ('RssAnon','RssFile','RssShmem','VmLck')}
            mem=dict(s.split() for s in (cg/'memory.stat').read_text().splitlines())
            events=dict(s.split() for s in (cg/'memory.events').read_text().splitlines())
            v=dict(phase=label,anon=st['RssAnon'],process=st,high=int(events['high']),current=int((cg/'memory.current').read_text()),
                   cg_anon=int(mem['anon']),shmem=int(mem['shmem']),ram_bytes=b.ram.bytes,entries=len(cache),
                   gpu_cache=b.cache.bytes,allocator={k:getattr(alloc,k) for k in ('arena','uordblks','fordblks','hblkhd')},**extra)
            print(json.dumps(v),file=out,flush=True)
        def hook(label):
            def returned(*args):
                if prefill: sample(label)
            return returned
        with ExitStack() as guards:
            guards.enter_context(patch.object(e.bank,'read',watched))
            for label,layer in [('embedding',net.model.embed_tokens),*[(f'layer-{i}',l) for i,l in enumerate(net.model.layers)]]:
                guards.callback(layer.register_forward_hook(hook(label)).remove)
            verify=kwargs['verify']
            def check(r,j,ref):
                nonlocal prefill
                assert ref is not None
                verify(r,j,ref)
                sample(f'verified-{j}',hashes=ref,interior=resident(b.ram.values),
                       copy_calls=dict(counts),copy_bytes=dict(sizes))
                prefill=False
                if j==8:
                    trim=libc.malloc_trim(0)
                    sample('trim-live',trim=trim,interior=resident(b.ram.values))
                    b.ram.clear()
                    sample('drop-cache')
                    sample('trim-empty',trim=libc.malloc_trim(0))
            sample('before')
            rec=previous(e,b,net,state,order,ids,old,**dict(kwargs,verify=check))
            assert len(rec['steps'])==9
            raise Done()
    with patch.object(packed,'history',warm):
        try: run_cold_loan.run(0,'base',False)
        except Done: return
    raise ValueError('did not stop after independently verified warm row')


if __name__=='__main__':
    if not __debug__: raise RuntimeError('require assertions')
    with open('ownership.jsonl','x') as out: run(out)
