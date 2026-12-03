"""Only row four: test adaptive authenticated first-use retention on the real incumbent."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from elastic_host import ElasticHost,replay
from scratch_handoff import renew
from thin_step import _verify
import run_cold_loan
import run_packed_thin as packed
import thin_packed_graph as graph
try:
    import harpq.host_extents as host
except ModuleNotFoundError as exc:
    if exc.name!='harpq.host_extents':raise
    import host_extents as host

LIMIT=1472<<20
RESERVE=48168960+7471104  # one largest live common projection plus the existing two-slot parent pipeline


class WarmFinished(Exception):pass


def run(mode):
    init=graph.HostProjections.__init__;history=packed.history;fixed=host.validate_host_step
    cg=Path('/sys/fs/cgroup')/next(x[3:] for x in Path('/proc/self/cgroup').read_text().splitlines()
                                   if x.startswith('0::')).lstrip('/')
    assert int((cg/'memory.high').read_text())==LIMIT
    cache=None;buf=None;steps=[];reads=[]
    def construct(obj,bank,e,names):
        nonlocal cache,buf
        init(obj,bank,e,names)
        assert cache is None and not obj.ram.values and not obj.cache.values and not e.held()
        plan=obj.ram.plan
        assert (len(plan),sum(plan.values()))==(29,400490496) and (bank.calls,bank.paid)==(67,182312960)
        live=max(bank.extents[bank.spec[n][0]][1] for n in obj.all)
        assert live==48168960 and len(bank.buf)==107520000
        graph.t.cuda.synchronize();bank.buf=buf=renew(bank.buf,live,os.sysconf('SC_PAGE_SIZE'))
        obj.ram=cache=ElasticHost(plan,LIMIT,RESERVE,mode,lambda:int((cg/'memory.current').read_text()))
    def verify(r,j,reference):
        kept=replay(cache.plan,cache.trace,LIMIT,RESERVE,mode)
        assert set(cache.values)==set(kept) and all(type(v) is bytes and len(v)==kept[k] for k,v in cache.values.items())
        retained=sum(kept.values());count=len(kept)
        assert (r['ram_bytes'],r['ram_entries'])==(retained,count)
        assert r['ram_hits']==([retained,count] if j else [0,0])
        assert (r['packed_cache'],r['entries'])==(1073479680,87)
        assert r['projection_h2d']==([997982208,73] if j else [2071461888,160])
        assert r['pipeline']==['ahead',7471104,448,416] and reference is not None
        expected=set(cache.plan)-set(kept) if j else set(cache.plan)
        assert len(reads)==len(expected) and {n for n,size in reads}==expected and all(cache.plan[n]==size for n,size in reads)
        _verify(r,j,reference,997982208-retained if j else 2071461888,73-count if j else 160)
        if mode=='all':fixed(r,j,reference)
        steps.append(dict(j=j,reads=list(reads),hashes=r['hashes'],common=r['common'],gates=r['gates'],
                          h2d=r['projection_h2d'],ram_hits=r['ram_hits']))
        reads.clear()
    def warm(e,b,net,st,order,ids,old,**kw):
        assert old['warm'] and old['row']==4 and b.b.buf is buf
        reader=b.b.read
        def record(n):
            data=reader(n)
            if n in cache.plan:reads.append([n,memoryview(data).nbytes])
            return data
        with patch.object(b.b,'read',record):
            result=history(e,b,net,st,order,ids,old,**kw)
        assert [s['hashes'] for s in steps]==[s[11:13] for s in old['steps']] and len(steps)==9
        out=dict(mode=mode,row=4,plan=cache.plan,trace=cache.trace,steps=steps,
                 guest=[s['guest'] for s in result['steps']],limit=LIMIT,reserve=RESERVE,
                 bytes=cache.bytes,scope=cg.name)
        with open('elastic.json','x') as f:json.dump(out,f,sort_keys=True)
        raise WarmFinished()
    with ExitStack() as stack:
        for obj,k,fn in ((graph.HostProjections,'__init__',construct),(packed,'history',warm),(host,'validate_host_step',verify)):
            stack.enter_context(patch.object(obj,k,fn))
        try:run_cold_loan.run(0,'base',False)
        except WarmFinished:return
    raise ValueError('did not stop before new inputs')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    run(sys.argv[1])
