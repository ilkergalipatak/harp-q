"""Full Mistral; the I/O thread sees only predeclared file offsets and disjoint mmap slots."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import mmap
import os
from time import monotonic_ns
from unittest.mock import patch
from paired_io import Raw
import thin_packed_graph as graph
from run_lane_auth_clock import clock,GPU,gpu_lock,torch,GroupAuth
from group_lookahead import PairPipeline

SIZE=3735552


def run(block,mode,*,observe=False):
    if mode not in ("inc","serial","ahead"):raise ValueError("unknown pipeline")
    with gpu_lock(GPU),torch.inference_mode(),torch.jit.optimized_execution(False),ExitStack() as ctx:
        if mode=="inc":
            clock(block%2,2,panel=block);return
        temporal=ctx.enter_context(open("temporal.jsonl","x")) if observe else None
        events=[]
        if observe:
            verify=GroupAuth.verify
            def observed(auth,stage,buf,mid,tail,row):
                a=monotonic_ns();verify(auth,stage,buf,mid,tail,row)
                events.append(("verify",row,stage,a,monotonic_ns()))
            ctx.enter_context(patch.object(GroupAuth,"verify",observed))
        real_io=Raw.io

        class Staged(graph.HostProjections):
            def __init__(self,b,e,names):
                super().__init__(b,e,names)
                bank=e.bank
                first=tuple(bank.buf[:2]);sizes=tuple(map(len,first))
                assert sizes==(2621440,1114112) and sum(sizes)==SIZE
                second=tuple(ctx.enter_context(mmap.mmap(-1,n)) for n in sizes)
                bank.slots=(first,second)
                for pair in bank.slots:
                    for v in pair:
                        for i in range(0,len(v),4096):v[i]=0
                pool=ctx.enter_context(ThreadPoolExecutor(1,thread_name_prefix="harpq-io"))
                pool.submit(lambda:None).result()
                def fetch(row,slot):
                    if observe:a=monotonic_ns()
                    n=os.preadv(bank.fd[0],bank.slots[slot],(row//8)*SIZE)
                    if observe:events.append(("read",row,slot,a,monotonic_ns()))
                    return n
                bank.pipe=self.pipe=PairPipeline(pool.submit,fetch,SIZE,groups=14,layers=32,ahead=mode=="ahead")
                ctx.callback(bank.pipe.drain)

            def receipt(self):
                v=super().receipt()
                calls,early=self.pipe.finish()
                assert (calls,early)==(448,416 if mode=="ahead" else 0)
                v["pipeline"]=[mode,2*SIZE,calls,early]
                if observe:
                    print(json.dumps(events,separators=(",",":")),file=temporal);events.clear()
                return v

        def io(bank,row,k,both=False):
            if k==2 and not both:return real_io(bank,row,k)
            if k!=0 or not both:raise ValueError("unexpected coupled read")
            slot=bank.pipe.take(row)
            bank.buf[:2]=bank.slots[slot]  # background may write only the other slot
            bank.paid+=SIZE;bank.phys+=1
        ctx.enter_context(patch.object(graph,"HostProjections",Staged))
        ctx.enter_context(patch.object(Raw,"io",io))
        clock(block%2,2,panel=block)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("block",type=int,choices=range(4));p.add_argument("mode")
    p.add_argument("--witness",action="store_true");a=p.parse_args()
    if not __debug__:raise RuntimeError("research checks require assertions")
    if a.witness:
        import observe_exchange_addresses as observer
        # Fresh guarded CUPTI observer from the pinned preceding study, with
        # only the full-model runner replaced. Direct reads from both threads.
        assert a.block==0 and os.environ["HARP_EXCHANGE_GUARDED"]=="1"
        with patch.object(observer,"run",lambda block,ignored:run(block,a.mode,observe=True)):
            observer.observe(0)
    else:run(a.block,a.mode)
