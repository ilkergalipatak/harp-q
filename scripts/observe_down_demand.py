"""Measure same-layer common scratch ownership in a qualified foreground model; no prefetch."""
import argparse
from contextlib import ExitStack
import json
import os
from time import monotonic_ns
from unittest.mock import patch
import observe_exchange_addresses as observer
import run_packed_thin as packed
from run_middle_proof import run


def observe(mode):
    saved=packed.history
    with open('common.jsonl','x') as sink:
        def history(e,b,net,state,order,ids,old,**kwargs):
            if old['warm']:return saved(e,b,net,state,order,ids,old,**kwargs)
            bank=b.b;read=bank.read;upload=b._upload;preadv=os.preadv
            table=bank._read.__globals__;sha=table['sha256']
            calls=[];uploads=[];active=None
            def disk(fd,buffers,off):
                if fd!=bank.fd:return preadv(fd,buffers,off)
                assert active is not None and len(active)==2
                s=monotonic_ns();n=preadv(fd,buffers,off);active.extend((off,n,s,monotonic_ns()));return n
            def hash_it(view):
                assert active is not None and len(active)==6
                s=monotonic_ns();out=sha(view);active.extend((s,monotonic_ns()));return out
            def extent(name):
                nonlocal active
                assert active is None
                active=[name,monotonic_ns()];body=read(name);assert body.obj is bank.buf
                active.append(monotonic_ns());assert len(active)==9
                calls.append(active);active=None;return body
            def copy(name):
                s=monotonic_ns();v=upload(name);uploads.append([name,s,monotonic_ns(),v.nbytes]);return v
            with ExitStack() as ctx:
                ctx.enter_context(patch.object(bank,'read',extent))
                ctx.enter_context(patch.object(b,'_upload',copy))
                ctx.enter_context(patch.object(os,'preadv',disk))
                ctx.enter_context(patch.dict(table,sha256=hash_it))
                result=saved(e,b,net,state,order,ids,old,**kwargs)
            print(json.dumps([old['row'],calls,uploads],separators=(',',':')),file=sink)
            return result
        with patch.object(packed,'history',history),patch.object(observer,'run',lambda b,_:run(b,mode,True)):
            observer.observe(0)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence requires assertions')
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('base','early'));a=ap.parse_args()
    assert os.environ['HARP_EXCHANGE_GUARDED']=='1';observe(a.mode)
