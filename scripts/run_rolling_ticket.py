"""Full Mistral: one admitted terminal at a time, no future-layer demand."""
import argparse
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
from time import monotonic_ns as now
from unittest.mock import patch
from first_banks import FirstPr
from one_gpu import Live,expand,t
from paired_io import Raw
from run_down_loan import run as incumbent
from down_loan import fence_upload
from run_lane_auth_clock import GroupAuth
from terminal_ticket import Stamp,Ticket,group_seals,read_lease
from terminal_chain import check_edges
from harpq.integrity import sha256_file as H


def run(block,mode,observe=False):
    assert H(Path(os.environ['TP'])/'rolling.json')=='4c67908b7558c2b54a329de1288e49369dcda3f7b2cbb9cca4d4914fc10bb70c'
    layers=total=0
    if mode=='base':incumbent(block,'early',observe)
    elif mode in ('early','serial'):
        original=Live.fill;bank=slot=seals=index=fence=None
        auth=GroupAuth(Path(os.environ['GQ'])/'lane.so',2,C.CDLL(os.environ['C']).hq_crc32c,C.CDLL('libcrypto.so.3').SHA256)
        rec=None;records=[]
        with ExitStack() as ctx:
            pool=ctx.enter_context(ThreadPoolExecutor(1,thread_name_prefix='harpq-terminal'))
            pool.submit(lambda:None).result()
            sink=ctx.enter_context(open('tickets.jsonl','x')) if observe else None
            def fetch(k):
                assert bank.ix[0] is index[0] and bank.ix[1] is index[1] and k.seals==seals[k.row]
                if observe:rec['start']=now()
                def verify(buf,row):
                    if observe:rec['disk_end']=now()
                    auth.verify(2,buf,*index,row)
                result=read_lease(k,bank.fd[1],bank.buf[2],os.preadv,verify)
                if observe:rec['checked']=now()
                return result
            def fill(e,l):
                nonlocal bank,slot,seals,index,fence,layers,total,rec
                if bank is None:
                    bank=e.bank;assert e.kind=='paired'
                    index=tuple(bank.ix);seals={r:group_seals(*index,r) for r in range(0,3584,8) if not (r//112)%2}
                    slot=Ticket(pool.submit,fetch,mode=='early',storage=bank.buf[2]);ctx.callback(slot.abort)
                    fence=t.cuda.Event(enable_timing=False,blocking=True)
                assert bank is e.bank and l==layers%32
                epoch=layers//32;slot.idle()
                high=bank.cache is not None
                row0=112*l
                hit=sum(r in bank.ready for r in range(row0,row0+112,8)) if high else 0
                assert hit in (0,14)
                if l%2 or hit:
                    original(e,l)
                else:
                    e.visits.append(l)
                    def consume(item):
                        nonlocal total
                        k,x,m=item;j=k.row-row0
                        if observe:rec['demand']=now()
                        body=slot.join(k)
                        if observe:rec['joined']=now()
                        # All shared accounting remains on the owner thread.
                        bank.paid+=k.size;bank.phys+=1;bank.count[2]+=1
                        cpu=t.frombuffer(body,dtype=t.uint8).reshape(8,-1)
                        if high:
                            assert k.row not in bank.ready
                            y=bank.cache[l//2,j:j+8];y.copy_(cpu)
                        else:y=cpu.cuda()
                        fence_upload(fence)
                        if observe:
                            rec['fenced']=now()
                            dev=y.view(-1)
                            check_edges(body,dev.nbytes,dev[:32].cpu().numpy().tobytes(),
                                        dev[-32:].cpu().numpy().tobytes())
                        del cpu,body
                        if observe:rec['uploaded']=now()
                        if high:bank.ready.add(k.row)
                        slot.release(k)
                        if observe:rec['released']=now()
                        expand[(8192,)](x,m,y,e.rank[l],e.w[0,128*j],0,True,1024,enable_fp_fusion=False)
                        if observe:rec['emitted']=now()
                        total+=1
                    previous=None
                    for row in range(row0,row0+112,8):
                        assert bank.pending is None
                        x=t.frombuffer(bank.read(0,row),dtype=t.uint8).cuda()
                        assert bank.pending==row
                        m=t.frombuffer(bank.read(1,row),dtype=t.uint8).cuda()
                        assert bank.pending is None and (bank.eligible is None if high else bank.eligible==row)
                        k=Stamp(epoch,l,row,row*122880,983040,seals[row])
                        bank.eligible=None  # immutable stamp supersedes the bank's scalar direct-take grant
                        if previous is not None:consume(previous);previous=None
                        if observe:
                            rec=dict(epoch=epoch,row=row,off=k.off,size=k.size,fill=high,opened=now())
                            records.append(rec)
                        slot.open(k);previous=(k,x,m)
                    consume(previous);slot.idle()
                layers+=1
                if observe and l==31:
                    print(json.dumps([epoch,records],separators=(',',':')),file=sink);records.clear()
            def guarded(e,l):
                try:return fill(e,l)
                except BaseException:
                    # Drain while the incumbent still owns the file and scratch.
                    try:
                        if slot is not None:slot.abort()
                    finally:t.cuda.synchronize()
                    raise
            ctx.enter_context(patch.object(FirstPr,'read',Raw.read))
            ctx.enter_context(patch.object(Live,'fill',guarded))
            incumbent(block,'early',observe)
            assert layers==27*32 and total==18*224
    else:raise ValueError('unknown ticket mode')
    with open('wave-mode.json','x') as f:
        json.dump(dict(mode=mode,layers=layers,terminal=total,
                       allocator=[os.getenv(k) for k in ('MALLOC_MMAP_THRESHOLD_','MALLOC_TRIM_THRESHOLD_')],
                       scope=json.loads(Path('worker.json').read_bytes())['scope']),f,sort_keys=True)


def observed_run(block,mode):
    try:import harpq.host_extents as host
    except ModuleNotFoundError as exc:
        if exc.name!='harpq.host_extents':raise
        import host_extents as host
    check=host.validate_host_step
    def verify(r,j,ref):
        try:check(r,j,ref)
        except ValueError:
            with open('rejected-step.json','x') as f:
                json.dump({k:r[k] for k in ('step','common','gates','guest','held','reserved','kv_bytes','hashes')},f)
            raise
    with patch.object(host,'validate_host_step',verify):run(block,mode,True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence needs assertions')
    p=argparse.ArgumentParser();p.add_argument('block',type=int,choices=range(4));p.add_argument('mode',choices=('base','serial','early'))
    p.add_argument('--witness',action='store_true');a=p.parse_args()
    if a.witness:
        import observe_exchange_addresses as obs
        assert a.block==0 and a.mode!='base' and os.environ['HARP_EXCHANGE_GUARDED']=='1'
        with patch.object(obs,'run',lambda b,_:observed_run(b,a.mode)):obs.observe(0)
    else:run(a.block,a.mode)
