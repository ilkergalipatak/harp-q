"""Two-sided observations at first eligible read. Stop before any RAM admission."""
import ctypes as C
import json
import mmap
import os
from pathlib import Path
from unittest.mock import patch

from first_charge import group_rss, parent_slots

class BoundaryReached(Exception): pass


def observe(out):
    cg = Path('/sys/fs/cgroup')/next(l[3:] for l in Path('/proc/self/cgroup').read_text().splitlines()
                                     if l.startswith('0::')).lstrip('/')
    assert os.sysconf('SC_PAGE_SIZE')==4096 and (cg/'memory.high').read_text().strip()==str(1472<<20)
    libc=C.CDLL('libc.so.6',use_errno=True)
    libc.mincore.argtypes=(C.c_void_p,C.c_size_t,C.POINTER(C.c_ubyte))
    bank=e=projection=None
    def resident(buf):
        assert type(buf) is mmap.mmap and len(buf)%4096==0
        vec=(C.c_ubyte*(len(buf)//4096))()
        addr=C.addressof(C.c_char.from_buffer(buf)); assert addr%4096==0
        if libc.mincore(addr,len(buf),vec): raise OSError(C.get_errno(),'mincore on owned mapping')
        return sum(v&1 for v in vec)*4096
    def sample(phase,**extra):
        def counters(file):
            return {k:int(v) for k,v in map(str.split,file.read_text().replace(':','').splitlines())}
        current=int((cg/'memory.current').read_text())
        mem=counters(cg/'memory.stat')
        events=counters(cg/'memory.events')
        proc={k:int(v.split()[0])*1024 for k,v in (l.split(':',1) for l in Path('/proc/self/status').read_text().splitlines())
              if k in ('RssAnon','RssFile','RssShmem')}
        with open('/proc/self/smaps') as maps: rss=group_rss(maps)
        model=None
        if bank is not None:
            slots=parent_slots(e.bank,phase)
            if slots is not None:
                assert list(map(len,slots))==[2621440,1114112]*2 and all(x is not bank.buf for x in slots)
            model=dict(common=[bank.calls,bank.paid],gate=list(e.counters()),
                       common_resident=resident(bank.buf),parent_resident=None if slots is None else [resident(x) for x in slots],
                       gpu=projection.cache.bytes,ram=projection.ram.bytes)
            assert model['ram']==0
        print(json.dumps(dict(phase=phase,scope=cg.name,current=current,
                              **{k:mem[k] for k in ('anon','file','kernel','shmem','file_mapped','file_dirty','pgmajfault','workingset_refault_file')},
                              high=events['high'],proc=proc,smaps=rss,read_bytes=counters(Path('/proc/self/io'))['read_bytes'],
                              model=model,**extra)),file=out,flush=True)

    sample('entry')
    # Preserve the normal transitive import order. Only sample after a real
    # top-level package returns; don't log arbitrary import or file names.
    import importlib._bootstrap as bootstrap
    original_load=bootstrap._find_and_load
    marked=set()
    def loaded(name,imp):
        result=original_load(name,imp)
        if name in ('torch','transformers','triton') and name not in marked and not getattr(result.__spec__,'_initializing',False):
            marked.add(name)
            sample('loaded-'+name)
        return result
    with patch.object(bootstrap,'_find_and_load',loaded):
        import measure_elastic_host as runtime
    sample('imports')
    init=runtime.graph.HostProjections.__init__;history=runtime.packed.history
    skeleton=runtime.packed.g.anchor_skeleton; original=runtime.ElasticHost
    def setup(obj,b,eng,names):
        nonlocal bank,e,projection
        init(obj,b,eng,names)
        bank,e,projection=b,eng,obj
        sample('model-setup')
    def skeleton_phase(*args,**kw):
        sample('before-skeleton')
        result=skeleton(*args,**kw)
        sample('after-skeleton')
        return result
    def warm(eng,b,net,state,order,ids,old,**kw):
        assert old['warm'] and old['row']==4 and eng is e and b is projection
        sample('prefill')
        hook=net.model.layers[0].register_forward_hook(lambda *_:sample('layer0'))
        try: return history(eng,b,net,state,order,ids,old,**kw)
        finally: hook.remove()
    class AtBoundary(original):
        def get(self,name,read):
            if name not in self.plan:return super().get(name,read)
            assert not self.seen and not self.values and name=='model.layers.16.mlp.down_proj'
            size=self.plan[name];assert size==33030144
            sample('before-extent',extent=size)
            before=(bank.calls,bank.paid)
            data=read(name)  # original O_DIRECT plus digest authentication
            assert memoryview(data).nbytes==size and (bank.calls,bank.paid)==(before[0]+1,before[1]+size)
            sample('after-extent',extent=size)
            raise BoundaryReached
    with patch.object(runtime.graph.HostProjections,'__init__',setup),patch.object(runtime.packed,'history',warm), \
         patch.object(runtime,'ElasticHost',AtBoundary),patch.object(runtime.packed.g,'anchor_skeleton',skeleton_phase):
        try: runtime.run('adaptive')
        except BoundaryReached:return
    raise RuntimeError('first eligible extent not reached')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    with open('phases.jsonl','x') as out: observe(out)
