"""Cold-start common scratch ownership transition, before the first inference loan."""
import ctypes as C
import json
import mmap
import os
from pathlib import Path
import sys
from unittest.mock import patch

import run_cold_loan
import run_packed_thin as packed
import thin_packed_graph as graph
from scratch_handoff import renew
from thin_common_bank import StreamCommon


class Done(Exception):
    pass


def run(mode):
    assert mode in ('base','renew')
    page=os.sysconf('SC_PAGE_SIZE');assert page==4096
    libc=C.CDLL('libc.so.6',use_errno=True)
    libc.mincore.argtypes=(C.c_void_p,C.c_size_t,C.POINTER(C.c_ubyte))
    old_init=graph.HostProjections.__init__;previous=packed.history
    ledger={};newbuf=None
    def state(buf,need):
        addr=C.addressof(C.c_char.from_buffer(buf));size=len(buf)
        assert addr%page==size%page==need%page==0
        vec=(C.c_ubyte*(size//page))()
        if libc.mincore(addr,size,vec):raise OSError(C.get_errno(),'common scratch residency unavailable')
        cut=need//page
        return [sum(v & 1 for v in part)*page for part in (vec[:cut],vec[cut:])]
    def construct(obj,bank,e,names):
        nonlocal newbuf
        old_init(obj,bank,e,names);assert type(bank) is StreamCommon and not ledger
        assert not obj.cache.values and not obj.ram.values and not e.held()
        assert (bank.calls,bank.paid)==(67,182312960)
        sizes=[bank.extents[bank.spec[n][0]][1] for n in obj.all]
        need=max(sizes);old=bank.buf;size=len(old)
        assert need==48168960 and size==107520000 and type(old) is mmap.mmap
        graph.t.cuda.synchronize()  # startup H2D consumers finished in BOTH arms
        before=state(old,need)
        if mode=='renew':
            bank.buf=renew(old,need,page)
            assert old.closed
        newbuf=bank.buf
        ledger.update(before=before,after=state(newbuf,need),mode=mode,size=size,need=need,closed=old.closed)
        assert (bank.calls,bank.paid)==(67,182312960)
    def warm(e,b,net,st,order,ids,old,**kwargs):
        assert old['warm'] and old['row']==4 and b.b.buf is newbuf and ledger
        r=previous(e,b,net,st,order,ids,old,**kwargs)
        assert len(r['steps'])==9 and [s['hashes'] for s in r['steps']]==[s[11:13] for s in old['steps']]
        assert len(b.ram.values)==29 and b.ram.bytes==400490496 and b.cache.bytes==1073479680
        ledger.update(end=state(newbuf,ledger['need']),hashes=[s['hashes'] for s in r['steps']],
                      pack_bill=[[s['common'],s['gates'],s['projection_h2d']] for s in r['steps']],
                      guest_observed=[s['guest'] for s in r['steps']])
        with open('scratch.json','x') as f:json.dump(ledger,f,sort_keys=True)
        raise Done()
    with patch.object(graph.HostProjections,'__init__',construct),patch.object(packed,'history',warm):
        try: run_cold_loan.run(0,'base',False)
        except Done:return
    raise ValueError('unexpected work after warm oracle')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    run(sys.argv[1])
