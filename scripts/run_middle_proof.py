"""Move only the current middle proof. The proven one-group read pipeline stays intact."""
import argparse
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
from time import monotonic_ns
from unittest.mock import patch

import run_group_lookahead as parent
from middle_ticket import MiddleTicket


def run(block,mode,observe=False):
    def mark(epochs,proofs):
        with open('mode.json','x') as f:
            json.dump(dict(mode=mode,epochs=epochs,proofs=proofs,
                           scope=json.loads(Path('worker.json').read_bytes())['scope']),f,sort_keys=True)
    if mode=='base':
        parent.run(block,'ahead',observe=observe);mark(0,0);return
    if mode not in ('serial','early'):raise ValueError('unknown middle mode')
    epoch=proofs=0;records=[];ticket=None;bank0=None
    raw,pipe=parent.Raw,parent.PairPipeline
    read,finish,drain=raw.read,pipe.finish,pipe.drain
    with ExitStack() as ctx:
        pool=ctx.enter_context(ThreadPoolExecutor(1,thread_name_prefix='harpq-proof'))
        pool.submit(lambda:None).result()
        auth=parent.GroupAuth(Path(os.environ['GQ'])/'lane.so',2,
                             C.CDLL(os.environ['C']).hq_crc32c,C.CDLL('libcrypto.so.3').SHA256)
        sink=ctx.enter_context(open('middle.jsonl','x')) if observe else None

        def fetch(bank,k,row):
            nonlocal ticket,bank0
            if ticket is None:
                bank0=bank
                def verify(key,buf):
                    nonlocal proofs
                    auth.verify(1,buf,*bank.ix,key[1]);proofs+=1
                ticket=MiddleTicket(pool.submit,verify,mode=='early')
            if bank is not bank0:raise ValueError('unexpected packet bank')
            if k==0:
                ticket.boundary()
                base=read(bank,0,row)  # Exact read and original blocking base proof (owned bytes).
            elif k!=1:raise ValueError('unexpected paired stage')
            group=bank.pipe.index-1;slot=group%2
            if bank.pending!=row or row!=group*8 or bank.buf[1] is not bank.slots[slot][1]:
                raise ValueError('packet bank or slot identity changed')
            key=(epoch,row,slot,448*epoch+group,1);buf=bank.buf[1]
            if k==0:
                if observe:records.append([*key,monotonic_ns()])
                ticket.open(key,buf)
                return base
            if observe:records[-1].append(monotonic_ns())
            ticket.take(key,buf)
            if observe:records[-1].append(monotonic_ns())
            result=bytearray(buf);bank.count[1]+=1;bank.pending=None
            if observe:records[-1].append(monotonic_ns())
            return result

        def boundary(p):
            nonlocal epoch
            ticket.boundary()
            if ticket.last!=448*epoch+447:raise ValueError('incomplete middle proof traversal')
            result=finish(p)
            if observe:
                assert len(records)==448
                print(json.dumps(records,separators=(',',':')),file=sink);records.clear()
            epoch+=1
            return result

        def teardown(p):
            # Staged bank registered this callback before its mmap slots are closed.
            try:
                if ticket is not None:ticket.abort()
            finally:drain(p)
        for obj,name,fn in ((raw,'read',fetch),(pipe,'finish',boundary),(pipe,'drain',teardown)):
            ctx.enter_context(patch.object(obj,name,fn))
        parent.run(block,'ahead',observe=observe)
        assert epoch==27 and proofs==epoch*448
        mark(epoch,proofs)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence requires assertions')
    ap=argparse.ArgumentParser();ap.add_argument('block',type=int,choices=range(4))
    ap.add_argument('mode',choices=('base','serial','early'));ap.add_argument('--witness',action='store_true')
    a=ap.parse_args()
    if a.witness:
        import observe_exchange_addresses as observer
        assert a.block==0 and os.environ['HARP_EXCHANGE_GUARDED']=='1'
        with patch.object(observer,'run',lambda b,ignored:run(b,a.mode,True)):observer.observe(0)
    else:run(a.block,a.mode)
