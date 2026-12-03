"""Bracket first-use model operations, without touching inputs after the warm oracle."""
from collections import Counter
from contextlib import ExitStack
import ctypes as C
import json
from pathlib import Path
import sys
from unittest.mock import patch

from measure_warm_ownership import Alloc
import diagnose_cold_warmup as oracle


def run(sink):
    import run_packed_thin as packed
    import thin_packed_graph as graph
    libc=C.CDLL('libc.so.6');libc.mallinfo2.restype=Alloc
    def inventory():
        with Path('/proc/self/maps').open() as f:
            return {s.split()[-1].rsplit('/',1)[-1] for s in f if '.so' in s}
    previous=packed.history
    def detail(e,b,net,state,order,ids,old,**kwargs):
        assert old['warm'] and old['row']==4
        mods=set(sys.modules);libs=inventory();done=False;emits=0
        def sample(label):
            nonlocal mods,libs
            if done:return
            names=set(sys.modules);mapped=inventory();alloc=libc.mallinfo2()
            st={k:int(v.split()[0])*1024 for k,v in (s.split(':',1) for s in Path('/proc/self/status').read_text().splitlines())
                if k in ('RssAnon','RssFile','RssShmem')}
            added=Counter('.'.join(n.split('.')[:2]) for n in names-mods)
            print(json.dumps(dict(label=label,anon=st['RssAnon'],file=st['RssFile'],ram=b.ram.bytes,
                                 heap=alloc.uordblks,mmap=alloc.hblkhd,modules=added,libs=sorted(mapped-libs))),
                  file=sink,flush=True)
            mods,libs=names,mapped
        def before(label):return lambda *unused:sample('before:'+label)
        def after(label):return lambda *unused:sample('after:'+label)
        layer=net.model.layers[0]
        with ExitStack() as hooks:
            for name,m in [('embed',net.model.embed_tokens),('rotary',net.model.rotary_emb),('block',layer),
                           *[(n,l) for n,l in layer.named_modules() if n]]:
                hooks.callback(m.register_forward_pre_hook(before(name)).remove)
                hooks.callback(m.register_forward_hook(after(name)).remove)
            def stop(*args):
                nonlocal done
                done=True
            hooks.callback(layer.register_forward_hook(stop).remove)
            emit=graph.expand
            def inspect(*a,**kw):
                nonlocal emits
                if done:return emit(*a,**kw)
                tag='emit-'+str(emits);emits+=1;sample('before:'+tag)
                value=emit(*a,**kw);sample('after:'+tag);return value
            hooks.enter_context(patch.object(graph,'expand',inspect))
            sample('built')
            return previous(e,b,net,state,order,ids,old,**kwargs)
    with patch.object(packed,'history',detail),open('warm-phases.jsonl','x') as oracle_sink:
        oracle.sink=oracle_sink;oracle.run()


if __name__=='__main__':
    if not __debug__: raise RuntimeError('require assertions')
    with open('runtime.jsonl','x') as out:run(out)
