"""Opt-in diagnostic session; leave the normal production bridge/wrapper unchanged."""
import ctypes as ct
from pathlib import Path

from harpq.model_phases import PHASES,decode_phases
from harpq.torch_projection import ProjectionSession,checked


class PhaseSession(ProjectionSession):
    def __init__(self,library,*args,**kwargs):
        dll=ct.CDLL(str(Path(library).resolve()))
        self.take=dll.hq_take_phases_v1
        self.take.argtypes=[ct.c_void_p,ct.POINTER(ct.c_uint64),ct.c_size_t]
        self.take.restype=ct.c_char_p
        self.extent_clocks=None
        if kwargs.get('extent_reads'):
            self.extent_clocks=dll.hq_peek_extent_clocks_v1
            self.extent_clocks.argtypes=self.take.argtypes
            self.extent_clocks.restype=ct.c_char_p
            self.extent_buffer=(ct.c_uint64*3)()
        label=dll.hq_phase_name_v1
        label.argtypes=[ct.c_size_t];label.restype=ct.c_char_p
        if ([label(i) for i in range(len(PHASES))]!=[s.encode() for s in PHASES] or
                label(len(PHASES)) is not None):raise ValueError('unknown native phase order')
        self.buffer=(ct.c_uint64*(1+2*len(PHASES)))()
        self.rows=[]
        super().__init__(library,*args,**kwargs)

    def _project(self,name,x,rows,prefix,prefill):
        y,c=super()._project(name,x,rows,prefix,prefill)
        if self.extent_clocks:
            checked(self.extent_clocks(self.handle,self.extent_buffer,3))
        checked(self.take(self.handle,self.buffer,len(self.buffer)))
        row=dict(matrix=name,**decode_phases(list(self.buffer),c,prefix))
        if self.extent_clocks:
            row['extent']=dict(zip(('groups','direct_readv_ns','crc_account_ns'),self.extent_buffer,strict=True))
        self.rows.append(row)
        return y,c

    def finish_step(self,order):
        if [r['matrix'] for r in self.rows]!=order:raise ValueError('wrong native observation sequence')
        result,self.rows=self.rows,[]
        return result
