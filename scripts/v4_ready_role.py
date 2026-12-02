"""One-shot handoff from drained CQEs to the unchanged prefix admission/packing code."""
import ctypes as ct
from harpq.channel_bands import LEAF
from harpq.integrity import sha256_file
from harpq.v4_completion_replay import BUILD,Ticket
from harpq.v4_prefix import BOOK
from v4_role_ring import RoleRing
from v4_live_auth import Auth


class CompletingRing(RoleRing):
    def __init__(self,lib):
        if sha256_file(lib)!=BUILD:raise ValueError('wrong completion binary')
        self._open_role(lib);self.complete=self.lib.hq_v4_completion
        self.complete.argtypes=self.op.argtypes+[ct.c_void_p,ct.c_char_p,ct.c_char_p,ct.c_int,ct.c_int,ct.c_void_p]
        self.op=self.read_checked;self.book=bytes.fromhex(BOOK)
        self.binding=None;self.ticket=None;self.log=[]

    def read_checked(self,handle,fd,offsets,lengths,n,addr,size,bill,trace):
        if self.binding is None or self.ticket is not None:raise RuntimeError('unbound or repeated completion')
        name,pins,up=self.binding;w=(ct.c_uint64*3)()
        rc=self.complete(handle,fd,offsets,lengths,n,addr,size,bill,trace,pins.ctypes.data,name,self.book,
                         int(up),2,w)
        if rc<0:return rc  # preserve the ordinary drained-I/O fallback
        if not w[0]==n or not 0<=w[2]<=w[1]<=n:raise RuntimeError('incomplete joined tasks')
        phys=tuple(j for off,length in zip(offsets,lengths,strict=True)
                     for j in range(off//LEAF,(off+length)//LEAF))
        self.ticket=Ticket((addr,pins.ctypes.data,name,up,phys),rc)
        self.log_ready=list(w)
        return 0  # bad proof is handled by Auth.pack via the original serial decoder


class CompletingAuth(Auth):
    def validate(self,buf,physical,pin,name,up):
        q=self.ring;t=q.ticket
        if t is None or buf.nbytes!=len(physical)*LEAF:raise RuntimeError('missing slab proof')
        q.ticket=None
        return t.consume((buf.ctypes.data,pin.ctypes.data,name,up,tuple(physical.tolist())))


def install(engine,verify_lib):
    q=engine.ring;auth=CompletingAuth(verify_lib,4);auth.ring=q;engine.auth=auth
    original=engine.pack_role
    def pack(n,i,up,ids):
        if q.binding is not None or q.ticket is not None:raise RuntimeError('previous role proof active')
        name,pins=auth.bind(n,engine.reader.roots[n],engine.cat[str(i)]['pages'],up)
        q.binding=(name,pins,up);q.log_ready=[0,0,0]
        try:
            result=original(n,i,up,ids)
            if q.ticket is not None:raise RuntimeError('unconsumed slab proof')
            q.receipts.append(q.log_ready)
            return result
        finally:q.binding=None;q.ticket=None
    q.receipts=[];engine.pack_role=pack
