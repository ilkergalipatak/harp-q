"""Authenticate the new small bank, reconstruct exact original endpoints, apply finer masks."""
import argparse
from hashlib import sha256
from pathlib import Path
from audit_ffn_floor import read
from harpq import mixtral_wsl as wsl
from harpq.channel_bands import LEAF
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.lazy_experts import bound_bytes
from harpq.split_purchase import ARMS as COARSE,CONTROL
from harpq.subband32 import ARMS,BUNDLE,UP,DN,INPUT_D,join,open_subframe
from harpq.v4_prefix import BOOK,frame
from harpq.w4_activation import CATALOG
from qgroup_study import GPU
from score_ffn_floor import run
from score_split_purchase import network
from score_v4_bank import engine

SPLIT='down60-twopass'


class Stream:
    def __init__(self,path,pins,cm,up,down,uh,crc):
        self.index=bound_bytes(path.with_suffix('.index'),pins[1],448*128)
        if len(self.index)!=448*128:raise ValueError('short index')
        self.f=path.open('rb');self.h=sha256();self.pin=pins[0];self.pos=0
        self.cm=cm;self.up=up;self.down=down;self.uh=uh;self.crc=crc
    def __enter__(self):return self
    def __exit__(self,*exc):self.f.close()
    def read(self,size):
        k=self.pos
        if size==1 and k==112:
            if self.f.read(1) or self.h.hexdigest()!=self.pin:raise ValueError('new file identity')
            return b''
        if size!=4*LEAF or k>=112:raise ValueError('unexpected full bank access')
        pts=[[] for _ in range(4)];pins=self.cm['pages'][k];self.pos+=1
        for lane in range(4):
            b=4*k+lane;root=bytes.fromhex(pins[0])
            for j in range(4):
                raw=self.f.read(DN if j else UP);self.h.update(raw);dig=sha256(raw).digest();off=(4*b+j)*32
                if dig!=self.index[off:off+32]:raise ValueError('wrong small leaf')
                pts[j].append(open_subframe(raw,self.down if j else self.up,b,max(j,1),root if j else self.uh[k],self.crc))
                if j:root=dig
        book=bytes.fromhex(BOOK);root=bytes.fromhex(pins[0]);fs=[]
        for j,p in enumerate(pts):
            raw=frame(self.down if j else self.up,0 if j else 128*k,k if j else 0,max(j,1),book,
                      root if j else self.uh[k],join(p,'down' if j else 'up'),self.crc)
            fs.append(raw)
            if j:root=sha256(raw).digest()
        return b''.join(fs)   # engine independently checks all original leaf and full-bank digests.


def small(a,arms):
    cat=read(a.sub/'catalog.json',a.sub_pin)
    if (cat['format'],cat['bank'],set(cat['layers']))!=('HQVS3201',VBANK,{str(i) for i in range(32)}):
        raise ValueError('different experimental format')
    class E(engine(a)):
        def __init__(self):
            super().__init__();self.extra_receipt.update(sub_bank=a.sub_pin,sub_bundle_bytes=BUNDLE,sub_index_bytes=448*128)
        def child_stream(self,i,cm,up,down,crc):
            return Stream(a.sub/f'L{i:02d}.sub',cat['layers'][str(i)],cm,up,down,self.uh,crc)
    return network(a,arms,{**COARSE,**ARMS},E)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','sub'):p.add_argument(k,type=Path)
    p.add_argument('sub_pin');p.add_argument('phase',choices=('sub-screen','sub-confirm','sub-proof'));p.add_argument('--choice',choices=list(ARMS));a=p.parse_args()
    screen=a.phase=='sub-screen'
    if screen==bool(a.choice):raise ValueError('unexpected choice')
    arms=(a.choice,) if a.phase=='sub-proof' else (CONTROL,SPLIT,*(ARMS if screen else (a.choice,)));a.vpin=VBANK;a.pin=CATALOG
    with wsl.gpu_lock(GPU):run(a,small(a,arms),arms,lambda d:d['format']=='B1-T1-ACT-1',input_pin=CAL_INPUT if screen else INPUT_D)
