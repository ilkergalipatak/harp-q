"""Read residency of the exact five already-allocated graph mappings at each RAM decision."""
import ctypes as C
import json
import mmap
import os
from pathlib import Path
from unittest.mock import patch

import measure_elastic_host as model
from host_reserve import bounds


def run():
    libc=C.CDLL('libc.so.6',use_errno=True)
    libc.mincore.argtypes=(C.c_void_p,C.c_size_t,C.POINTER(C.c_ubyte))
    page=os.sysconf('SC_PAGE_SIZE');assert page==4096
    init=model.graph.HostProjections.__init__;base=model.ElasticHost
    owners=[];observations=[];identity=None
    def owner(obj,bank,e,names):
        init(obj,bank,e,names)
        assert not owners
        owners.extend([bank,e])
    def present(buf,n):
        assert type(buf) is mmap.mmap and len(buf)>=n>0 and n%page==0
        addr=C.addressof(C.c_char.from_buffer(buf));assert addr%page==0
        bits=(C.c_ubyte*(n//page))()
        if libc.mincore(addr,n,bits):raise OSError(C.get_errno(),'unable to query owned scratch')
        return sum(x&1 for x in bits)*page
    class Observed(base):
        def __init__(self,plan,limit,reserve,mode,sample):
            def read_charge():
                nonlocal identity
                charge=sample()  # unchanged value passed to the real policy
                bank,e=owners
                slots=[buf for pair in e.bank.slots for buf in pair]
                ptrs=[id(x) for x in [bank.buf,*slots]]
                if identity is None:identity=ptrs
                assert ptrs==identity and len(set(ptrs))==5
                assert len(bank.buf)==107520000 and list(map(len,slots))==[2621440,1114112]*2
                common=present(bank.buf,48168960)
                pair_pages=[present(x,len(x)) for x in slots]
                n=plan[self.pending_name]
                regular,shadow=bounds(charge,n,limit,48168960,common,7471104)
                observations.append([self.pending_name,n,charge,common,pair_pages,regular,shadow])
                return charge
            super().__init__(plan,limit,reserve,mode,read_charge)
        def get(self,name,read):
            self.pending_name=name
            return super().get(name,read)
    with patch.object(model.graph.HostProjections,'__init__',owner),patch.object(model,'ElasticHost',Observed):
        model.run('adaptive')
    r=json.loads(Path('elastic.json').read_bytes())
    assert len(observations)==29 and [v[:3]+[v[-2]] for v in observations]==r['trace']
    with open('resident.json','x') as f:json.dump(observations,f)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    run()
