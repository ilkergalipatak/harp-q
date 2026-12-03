"""Full Mistral: lease the original common-file staging buffer, never another projection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
from threading import local
from time import monotonic_ns
from unittest.mock import patch
import run_packed_thin as packed
import run_group_lookahead as parent
from down_loan import DownLoan,fence_upload,native_layers
from harpq.integrity import sha256_file as H

SCREEN='a727238acf0085e424a19628cd50a16eb1876b384b29adaba6ba1991cc361459'


def run(block,mode,observe=False,*,cold=None,external=(),on_epoch=None):
    path=Path(os.environ['MP'])/'screen.json';assert H(path)==SCREEN
    sizes={int(k):v for k,v in json.loads(path.read_bytes())['by_layer'].items()}
    assert set(sizes)==set(range(23,32)) and sum(sizes.values())==388104192
    scheduled=native_layers(sizes,external)
    epoch=total=0
    if mode=='base':parent.run(block,'ahead',observe=observe)
    elif mode in ('serial','early'):
        underlying=packed.history
        with ExitStack() as ctx:
            pool=ctx.enter_context(ThreadPoolExecutor(1,thread_name_prefix='harpq-common'))
            pool.submit(lambda:None).result()
            sink=ctx.enter_context(open('loans.jsonl','x')) if observe else None
            def history(e,b,net,state,order,ids,old,**kwargs):
                nonlocal epoch,total
                common=b.b;raw=e.bank;read=common.read;upload=b._upload;pair=raw.read;finish=raw.pipe.finish
                fence=parent.torch.cuda.Event(enable_timing=False,blocking=True)
                records=[];completed=0;uploading=None;record=None;tls=local();released=[]
                names={l:f'model.layers.{l}.mlp.down_proj' for l in sizes}
                def keyof(layer):
                    name=names[layer];wire=common.spec[name][0];off,n=common.extents[wire]
                    assert n==sizes[layer] and name not in b.plan and name not in b.ram.plan
                    return (epoch,layer,name,off,n,common.seals[wire],32*epoch+layer)
                def fetch(key):
                    if observe:tls.record=record;record['start']=monotonic_ns()
                    try:return read(key[2])  # unchanged O_DIRECT, SHA and accounting
                    finally:
                        if observe:record['end']=monotonic_ns();tls.record=None
                loan=DownLoan(pool.submit,fetch,common.buf,mode=='early')
                def group(k,row):
                    nonlocal record
                    value=pair(k,row)
                    if k==0 and epoch%9 and row%112==0 and row//112 in scheduled:
                        l=row//112;key=keyof(l)
                        if key[2] in b.cache.values or key[2] in b.ram.values:raise ValueError('already resident')
                        if observe:record=dict(key=key,trigger=monotonic_ns());records.append(record)
                        loan.open(key)
                    return value
                def common_read(name):
                    if loan.key is None:
                        loan.idle();return read(name)
                    if name!=uploading or name!=loan.key[2]:raise ValueError('intervening common read')
                    key=keyof(loan.key[1])
                    if observe:record['demand']=monotonic_ns()
                    view=loan.borrow(key)
                    if observe:record['joined']=monotonic_ns()
                    return view
                def send(name):
                    nonlocal completed,uploading
                    if loan.key is None:return upload(name)
                    key=keyof(loan.key[1])
                    if name!=key[2] or key!=loan.key:raise ValueError('unexpected common upload')
                    uploading=name
                    try:
                        device=upload(name)  # original blocking CPU -> GPU transfer
                        if device.nbytes!=key[4]:raise ValueError('wrong upload size')
                        if observe:record['framework_return']=monotonic_ns()
                        fence_upload(fence)
                        if observe:record['uploaded']=monotonic_ns()
                        loan.release(key);completed+=1;released.append(key[1])
                        if observe:record['released']=monotonic_ns()
                        return device
                    except BaseException:
                        parent.torch.cuda.synchronize();raise
                    finally:uploading=None
                def boundary():
                    nonlocal epoch,total,completed
                    loan.idle()
                    wanted=scheduled if epoch%9 else ()
                    if completed!=len(wanted) or tuple(released)!=wanted:raise ValueError('wrong native loan releases')
                    if on_epoch is not None:on_epoch(epoch,tuple(released))
                    released.clear()
                    ans=finish()
                    if observe:
                        print(json.dumps([epoch,records],separators=(',',':')),file=sink);records.clear()
                    epoch+=1;total+=completed;completed=0;return ans
                with ExitStack() as hooks:
                    if observe:
                        disk=os.preadv;table=common._read.__globals__;sha=table['sha256']
                        def timed_io(fd,bufs,off):
                            r=getattr(tls,'record',None)
                            if r is None:return disk(fd,bufs,off)
                            assert fd==common.fd and len(bufs)==1 and bufs[0].obj is common.buf
                            a=monotonic_ns();n=disk(fd,bufs,off);r['disk']=[off,n,a,monotonic_ns()];return n
                        def timed_sha(v):
                            r=getattr(tls,'record',None)
                            if r is None:return sha(v)
                            assert v.obj is common.buf
                            a=monotonic_ns();h=sha(v);r['sha']=[a,monotonic_ns()];return h
                        hooks.enter_context(patch.object(os,'preadv',timed_io))
                        hooks.enter_context(patch.dict(table,sha256=timed_sha))
                    for obj,n,f in ((raw,'read',group),(common,'read',common_read),(b,'_upload',send),(raw.pipe,'finish',boundary)):
                        hooks.enter_context(patch.object(obj,n,f))
                    hooks.callback(loan.abort)
                    if cold is not None:hooks.enter_context(cold(b,raw,pool,epoch,old,observe))
                    return underlying(e,b,net,state,order,ids,old,**kwargs)
            ctx.enter_context(patch.object(packed,'history',history))
            parent.run(block,'ahead',observe=observe)
            assert (epoch,total)==(27,24*len(scheduled))
    else:raise ValueError('unknown loan mode')
    with open('loan-mode.json','x') as f:
        json.dump(dict(mode=mode,epochs=epoch,count=total,scope=json.loads(Path('worker.json').read_bytes())['scope']),f,sort_keys=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence requires assertions')
    ap=argparse.ArgumentParser();ap.add_argument('block',type=int,choices=range(4));ap.add_argument('mode',choices=('base','serial','early'))
    ap.add_argument('--witness',action='store_true');a=ap.parse_args()
    if a.witness:
        import observe_exchange_addresses as observer
        assert a.block==0 and os.environ['HARP_EXCHANGE_GUARDED']=='1'
        with patch.object(observer,'run',lambda b,_:run(b,a.mode,True)):observer.observe(0)
    else:run(a.block,a.mode)
