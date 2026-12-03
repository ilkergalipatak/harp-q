"""One current-layer cold prefill loan, multiplexed onto the incumbent common worker."""
from contextlib import ExitStack,contextmanager
import json
import os
from pathlib import Path
import sys
from threading import local
from time import monotonic_ns as now
from unittest.mock import patch
import run_down_loan as down
import run_rolling_ticket as wave
import thin_packed_graph as graph
from down_loan import ColdDownLoan,fence_upload
from prefill_ownership import first_fp32
from audit_down_loan import H,load

ORACLE='c6fcac524a439c861983d65bf663fff41aa04bc29ca08fda80ab500a325218d7'


def run(block,mode,observe):
    ox=Path(os.environ['OX']);assert H(ox/'report.json')==ORACLE
    design=load(ox/'report.json');assert design['qualifies']
    plan=[(l,t,n) for l,t,n,*_ in design['rows'][0]['layers']]
    assert plan==[(l,t,n) for l,t,n,*_ in design['rows'][1]['layers']]
    assert mode in ('base','serial','early');counts=[]
    with ExitStack() as outer:
        sink=outer.enter_context(open('cold.jsonl','x')) if observe else None
        @contextmanager
        def cold(b,raw,pool,epoch,old,tracing):
            assert tracing==observe and epoch==9*len(counts) and not b.cache.values and not b.ram.values
            bank=b.b;direct=bank.read;pair=raw.read;get=b.cache.get;emit=graph.expand;end=raw.pipe.finish
            keys=[]
            for l,t,n in plan:
                name=f'model.layers.{l}.mlp.down_proj';wire=bank.spec[name][0];off,size=bank.extents[wire]
                assert l==len(keys) and size==n and t==('gpu' if name in b.plan else 'host' if name in b.ram.plan else 'transient')
                keys.append((epoch,l,name,off,n,bank.seals[wire],epoch*32+l))
            assert len(keys)==32
            ff=graph.t.cuda.Event(blocking=True,enable_timing=False)
            recs=[];others=[];r=dev=None;done=0;tls=local()
            def fetch(key):
                if key!=keys[key[1]]:raise ValueError('changed cold catalog identity')
                if observe:tls.record=r;r['start']=now()
                try:return direct(key[2])
                finally:
                    if observe:r['verified']=now();tls.record=None
            q=ColdDownLoan(pool.submit,fetch,bank.buf,mode=='early',epoch)
            def group(k,row):
                nonlocal r
                value=pair(k,row)
                if k==0 and row%112==0:
                    key=keys[row//112];name=key[2]
                    if name in b.ram.values or name in b.cache.values:raise ValueError('cold read of resident extent')
                    if observe:r=dict(key=key,trigger=now());recs.append(r)
                    q.open(key)
                return value
            def read(name):
                if q.key is None:
                    q.idle()
                    if observe:others.append((name,now()))
                    return direct(name)
                if name!=q.key[2]:raise ValueError('intervening cold scratch read')
                if observe:r['demand']=now()
                result=q.borrow(keys[q.key[1]])
                if observe:r['joined']=now()
                return result
            def demand(name,upload):
                nonlocal dev
                if q.key is None:return get(name,upload)
                if name!=q.key[2] or dev is not None:raise ValueError('intervening cold projection')
                dev=get(name,upload);l=q.key[1];tier=plan[l][1];host=b.ram.values.get(name)
                if (dev.nbytes!=q.key[4] or not dev.is_cuda or (b.cache.values.get(name) is dev)!=(tier=='gpu')
                    or (name in b.cache.values)!=(tier=='gpu') or (host is not None)!=(tier=='host')
                    or host is not None and (type(host)!=bytes or len(host)!=dev.nbytes)):
                    raise ValueError('wrong physical cold admission')
                if observe:r['tier']=tier;r['admitted']=now()
                return dev
            def expand(p,w,*a,**kw):
                nonlocal dev,done
                if dev is None:return emit(p,w,*a,**kw)
                if p is not dev or q.view is None:raise ValueError('wrong cold consumer')
                if observe:
                    r['edge_start']=now()
                    for v,i in ((p[:32],slice(None,32)),(p[-32:],slice(-32,None))):
                        if v.cpu().numpy().tobytes()!=bytes(q.view[i]):raise ValueError('wrong cold packed edge')
                    r['launch']=now()
                out=emit(p,w,*a,**kw);fence_upload(ff)
                if observe:
                    kind=bank.rows[bank.spec[q.key[2]][0]][3];expected=first_fp32(q.view,kind)
                    r['post_begin']=now();actual=out.view(-1)[:2].cpu().numpy().tobytes()
                    if expected!=actual:raise ValueError('wrong expanded cold output')
                    r['out']=[kind,expected.hex(),actual.hex()]
                q.release(q.key);dev=None;done+=1
                if observe:r['released']=now()
                return out
            with ExitStack() as hooks:
                def finish():
                    q.idle()
                    if done!=32 or dev is not None:raise ValueError('incomplete cold prefill')
                    counts.append(done)
                    if observe:print(json.dumps([old['row'],epoch,recs,others],separators=(',',':')),file=sink)
                    hooks.close()  # restore original decode graph before the first decode
                    return end()
                if observe:
                    real=bank._read
                    def checked(cb,buf,extent,seal):
                        record=getattr(tls,'record',None)
                        if record is None:return real(cb,buf,extent,seal)
                        assert buf is bank.buf and tuple(extent)==tuple(record['key'][3:5]) and seal==record['key'][5]
                        def direct_io(off,view):
                            assert view.obj is bank.buf and 'io' not in record
                            a=now();n=cb(off,view);record['io']=[a,now(),off,n];return n
                        return real(direct_io,buf,extent,seal)
                    hooks.enter_context(patch.object(bank,'_read',checked))
                for obj,n,f in ((raw,'read',group),(bank,'read',read),(b.cache,'get',demand),
                                (graph,'expand',expand),(raw.pipe,'finish',finish)):
                    hooks.enter_context(patch.object(obj,n,f))
                try:yield
                except BaseException:
                    graph.t.cuda.synchronize();raise
                finally:q.abort()
        if mode!='base':
            outer.enter_context(patch.object(wave,'incumbent',lambda b,m,o:down.run(b,m,o,cold=cold)))
        (wave.observed_run(block,'early') if observe else wave.run(block,'early'))
    assert counts==([] if mode=='base' else [32]*3)
    with open('cold-mode.json','x') as f:json.dump(dict(mode=mode,counts=counts,scope=load(Path('worker.json'))['scope']),f)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    _,b,mode,action=sys.argv
    if action=='observe':
        import observe_exchange_addresses as obs
        assert b=='0' and mode!='base' and os.environ['HARP_EXCHANGE_GUARDED']=='1'
        with patch.object(obs,'run',lambda block,_:run(block,mode,True)):obs.observe(0,warm_cupti=True)
    elif action=='clock':run(int(b),mode,False)
    else:raise ValueError('expected observe or clock')
