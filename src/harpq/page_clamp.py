"""Oracle-aided counterfactual, never a deployment policy. Row/plan pins are for teacher64 row 0."""
from hashlib import sha256
import numpy as np
from .lazy_experts import bound_bytes
from .qlayer import micro_pages

PINS={
    'wiki':('f6d94da4daa9752be8c5c36b20920dd26977c2758bd2ea7c8eb3eb79aa4704f2',
            '082d427e74173f2920feffcbab6131f856579514109bd17449e09ec5ac019df3',
            '9c51759758352dbe1549a05f2eb4ba0486f1e4297389de381065bda5c1736e0c'),
    'play':('a2694d017ec361ba8ce5111af0b50de9146fbbdf3ef351f57259432482a2abbb',
            '9e5b5022e34532ad897dbd091ed327bf48c7964f4a6d839ed4b606fac72dde32',
            'ec85a76dbf439dfe3dd4d5efc01e99e40c3deb278126c601b1615abbeead9a00')}
JOBS=(('all','wiki'),('all','play'),('prefill','wiki'),('decode','wiki'))
SHAPE=(64,32,59)


def pack_bands(pages):
    if pages.dtype!=np.uint16 or pages.shape!=(64,32,472):raise ValueError("wrong archived selection")
    bands=(pages[...,::8]//8).astype('<u2')
    if not np.array_equal(micro_pages(bands),pages):raise ValueError("not ranked whole eight-page bands")
    return bands


def load_clamp(path,key,history,arm):
    _,pin,ids=PINS[key]
    if len(history)!=64 or any(type(t) is not int or not 0<=t<32000 for t in history
            ) or sha256(np.asarray(history,dtype='<u2').tobytes()).hexdigest()!=ids:
        raise ValueError("wrong teacher history for frozen choices")
    return PageClamp(np.frombuffer(bound_bytes(path,pin,64*32*59*2),dtype='<u2').reshape(SHAPE),arm)


class PageClamp:
    def __init__(self,table,arm):
        if arm not in ('all','prefill','decode') or table.shape!=SHAPE or table.dtype!=np.uint16:
            raise ValueError("wrong frozen choice geometry or phase")
        micro_pages(table)
        self.table=table;self.arm=arm
        self.seen=np.zeros((64,32),dtype=bool);self.natural=np.empty(SHAPE,dtype='<u2')

    def choose(self,t,i,proposal):
        if not (isinstance(t,int) and 0<=t<64 and 0<=i<32) or self.seen[t,i]:
            raise ValueError("invalid or duplicated selector coordinate")
        if proposal.shape!=(59,):raise ValueError("incomplete proposal")
        micro_pages(proposal)
        self.natural[t,i]=proposal;self.seen[t,i]=True
        return self.table[t,i] if self.arm=='all' or (self.arm=='prefill')==(t<16) else proposal

    def finish(self):
        if not self.seen.all():raise ValueError("incomplete clamped model")
        return self.natural.tobytes()


def verify_applied(arm,dense,natural,pages):
    if arm not in ('all','prefill','decode') or natural.shape!=SHAPE or dense.shape!=SHAPE:
        raise ValueError("unrecognized clamp scope")
    micro_pages(natural);applied=pack_bands(pages);summary={}
    for phase,s in [('prefill',slice(0,16)),('decode',slice(16,64))]:
        d,n,a=dense[s],natural[s],applied[s]
        if not np.array_equal(a,d if arm in ('all',phase) else n):
            raise ValueError("applied pages violate recorded original decision or frozen phase")
        summary[phase]={}
        for key,v in [('natural',n),('applied',a)]:
            summary[phase][key+'_sets']=int(np.any(np.sort(v,axis=-1)!=np.sort(d,axis=-1),axis=-1).sum())
            summary[phase][key+'_ranks']=int(np.any(v!=d,axis=-1).sum())
    return summary
