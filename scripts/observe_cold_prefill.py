"""Untimed first-use witness inside the existing early ticket graph. No speculative read."""
from contextlib import ExitStack
import json
import os
from time import monotonic_ns as now
from unittest.mock import patch
import observe_exchange_addresses as obs
import run_packed_thin as packed
import thin_packed_graph as graph
from run_rolling_ticket import observed_run
from prefill_ownership import first_fp32


def observe():
    history=packed.history
    with open('prefill.jsonl','x') as sink:
        def trace(e,b,net,state,order,ids,old,**kwargs):
            bank=b.b;records=[];r=source=device=None
            read=bank.read;host=b.ram.get;get=b.cache.get;disk=os.preadv
            table=bank._read.__globals__;sha=table['sha256'];expand=graph.expand
            fence=graph.t.cuda.Event(blocking=True,enable_timing=False)

            def io(fd,bufs,off):
                if r is None or fd!=bank.fd:return disk(fd,bufs,off)
                assert len(bufs)==1 and bufs[0].obj is bank.buf and 'io' not in r
                a=now();n=disk(fd,bufs,off);r['io']=[a,now(),off,n];return n

            def verify(v):
                if r is None:return sha(v)
                assert v.obj is bank.buf and 'io' in r and 'sha' not in r
                a=now();h=sha(v);r['sha']=[a,now(),h.hexdigest()];return h

            def extent(name):
                nonlocal source
                if r is None:return read(name)
                assert r['name']==name and source is None
                r['read']=now();body=read(name);r['verified']=now()
                assert body.obj is bank.buf and r['io'][3]==body.nbytes
                source=body;return body

            def ram(name,fetch):
                if r is None:return host(name,fetch)
                assert name==r['name'] and name not in b.ram.values
                v=host(name,fetch);r['host_return']=now()
                if name in b.ram.plan:
                    assert type(v) is bytes and b.ram.values[name] is v and len(v)==source.nbytes
                    r['tier']='host'
                else:
                    assert v is source and name not in b.ram.values
                    r['tier']='transient'
                return v

            def first(name,fetch):
                nonlocal r,device
                if len(records)==160:return get(name,fetch)
                assert r is None and name not in b.cache.values
                r=dict(name=name,begin=now())
                device=get(name,fetch);r['gpu_return']=now()
                assert device.is_cuda and device.nbytes==r['io'][3]
                if name in b.plan:
                    assert b.cache.values[name] is device and r['tier']=='transient'
                    r['tier']='gpu'
                else:assert name not in b.cache.values
                return device

            def consume(p,w,*args,**kw):
                nonlocal r,source,device
                if r is None:return expand(p,w,*args,**kw)
                assert p is device and source.obj is bank.buf
                if r['name'].endswith('.mlp.down_proj'):
                    r['edge_start']=now()
                    for v,i in ((p[:32],slice(None,32)),(p[-32:],slice(-32,None))):
                        if v.cpu().numpy().tobytes()!=bytes(source[i]):
                            raise ValueError('down projection device/source edge mismatch')
                    r['launch']=now()
                    result=expand(p,w,*args,**kw)
                    fence.record();fence.synchronize();assert fence.query()
                    r['fenced']=now()
                    wire=bank.spec[r['name']][0];kind=bank.rows[wire][3]
                    expected=first_fp32(source,kind);r['post_begin']=now()
                    actual=result.view(-1)[:2].cpu().numpy().tobytes()
                    if actual!=expected:raise ValueError('expanded projection readback mismatch')
                    r['out']=[kind,expected.hex(),actual.hex()]
                else:result=expand(p,w,*args,**kw)
                r['consumed']=now();records.append(r);r=source=device=None
                return result

            with ExitStack() as hooks:
                for obj,key,f in ((bank,'read',extent),(b.ram,'get',ram),(b.cache,'get',first),
                                   (graph,'expand',consume),(os,'preadv',io)):
                    hooks.enter_context(patch.object(obj,key,f))
                hooks.enter_context(patch.dict(table,sha256=verify))
                result=history(e,b,net,state,order,ids,old,**kwargs)
            assert r is source is device is None and len(records)==160
            print(json.dumps([old['row'],records],separators=(',',':')),file=sink)
            return result
        with patch.object(packed,'history',trace),patch.object(obs,'run',lambda b,_:observed_run(b,'early')):
            obs.observe(0,warm_cupti=True)


if __name__=='__main__':
    if not __debug__ or os.environ.get('HARP_EXCHANGE_GUARDED')!='1':raise RuntimeError('guarded witness only')
    observe()
