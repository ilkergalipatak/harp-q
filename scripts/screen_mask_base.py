"""Offline MB1 byte screen over the source packets used in real GPU-0 runs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from qualify_base_inflate import BASES,SCREEN
from screen_base_transport import read,require,sources,physical_cells
from harpq.anchor_native import CompactReader
from harpq.anchor_residency import sizes
from harpq.down_transport import base_bill
from harpq.integrity import sha256_file
from harpq.mask_base import geometry,MaskBaseCodec
from harpq.mistral_cell_reader import CellReader

CLOCK='66cef4259c5be38e3aba4e92ed646d21ba14aa9f4e74a0734f0bfa211b634822'


def measure(a,groups):
    from harpq.mistral_packing import native_checksum
    from screen_k_attest import CRC
    require(sha256_file(a.crc)==CRC);crc=native_checksum(a.crc);codec=MaskBaseCodec(a.lib)
    rows={}
    for root,idx,mc1 in groups:
        rd=(CellReader if mc1 else CompactReader)(root,idx,checksum=crc)
        try:
            for n,m in sorted(idx.items()):
                f,b=sizes(m,1);x=np.empty(b,'u1')
                require(rd.load(n,1,x)==(1,f,b))
                w,stat=codec.encode(x,*m['shape'])
                restored=codec.decode(w,*m['shape'])
                require(np.array_equal(x,restored))
                rows[n]=dict(plain=b,wire=len(w),mode=int(w[0]),sha=sha256(restored).hexdigest(),
                             encoded=sha256(w).hexdigest(),**stat)
        finally:rd.close()
    return dict(format='MB1',lib=sha256_file(a.lib),rows=rows)


def replay(a,groups):
    require(read(a.base/'verified.json',SCREEN)['advance'] and
            not read(a.base/'gpu-v1/clock-v2/verified.json',CLOCK)['advance'])
    ref=read(a.base/'stages.json',BASES)['rows'];data=read(a.stages,a.pin)
    mats={n:m for _,idx,_ in groups for n,m in idx.items()}
    rows=data['rows'];require(set(rows)==set(mats)==set(ref) and data['format']=='MB1' and len(rows)==224)
    for n,v in rows.items():
        r,c=mats[n]['shape'];w=r*c;plain,head=geometry(r,c);counts=v['classes']
        require(len(counts)==4 and all(type(x)==int and x>=0 for x in counts) and sum(counts)==w//8)
        bits=3*counts[1]+5*counts[2]+8*counts[3]
        require(bits<=8*v['payload']<=bits+7*(w//256))
        coded=(head+v['payload']+4)&~3
        require(v['mode']==int(coded<plain+4) and v['wire']==min(plain+4,coded) and
                v['plain']==ref[n]['plain']==plain and v['sha']==ref[n]['sha'] and
                len(bytes.fromhex(v['encoded']))==32)
    caps={};seen=0
    for cap,gpu,actual,_ in physical_cells(a.base.parent/'replicate-midpoint-v1',mats):
        seen+=1;bill=base_bill(rows,gpu,actual)
        sent=[v for n,v in rows.items() if n not in gpu]
        bill['masked_matrices']=sum(v['mode'] for v in sent)
        bill['classes']=[sum(v['classes'][i] for v in sent) for i in range(4)]
        if str(cap) in caps:require(caps[str(cap)]==bill)
        caps[str(cap)]=bill
    require(seen==4 and set(caps)=={'2','4'})
    return dict(stages=a.pin,lib=data['lib'],prior_clock=CLOCK,caps=caps,
                advance=all(v['advance'] for v in caps.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='cmd',required=True)
    for cmd in ('measure','replay'):
        s=subs.add_parser(cmd)
        for k in ('anchor','group','mc1'):s.add_argument(k,type=Path)
        if cmd=='measure':
            s.add_argument('crc',type=Path);s.add_argument('lib',type=Path)
        else:
            s.add_argument('base',type=Path);s.add_argument('stages',type=Path);s.add_argument('pin')
    a=p.parse_args();groups=sources(a.anchor,a.group,a.mc1)
    print(json.dumps((measure if a.cmd=='measure' else replay)(a,groups),sort_keys=True,allow_nan=False))
