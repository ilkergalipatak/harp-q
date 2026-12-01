"""Direct-file and pinned H2D spot replay, not an end-to-end inference or clock."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
import torch
from audit_mlp_leaf_trade import inspect
from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.anchor_native import CompactReader
from harpq.anchor_residency import sizes
from harpq.down_generation import PACK, MixedReader
from harpq.lazy_experts import bound_bytes
from harpq.mc1_band_device import leaf_wire
from harpq.mc1_band_file import fetch
from harpq.mlp_leaf_trade import ARMS, bill, request
from harpq.qleaf import LeafIndex, open_pages, read_selected
from harpq.qswap import MAP
from marian_encoder_stage import checksum
from qgroup_study import GPU, MANIFEST, write
from qswap_wire import PACKAGE

FIXTURE='12673876bd16ac92802a5f1da0d69aec19e738cf0064be14067776d512faade5'


def aligned(n):
    buf=torch.empty(n+4095,dtype=torch.uint8,pin_memory=True)
    offset=(-buf.data_ptr())%4096
    return buf[offset:offset+n]


def upload(buf):
    if not buf.is_pinned():raise ValueError('DMA requires pinned host memory')
    target=torch.empty_like(buf,device='cuda')
    target.copy_(buf,non_blocking=True)
    if not torch.equal(target.cpu(),buf):raise ValueError('device readback differs')
    return target.numel(),sha256(buf.numpy()).hexdigest()


def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    control=inspect(a.root,a.pins)
    raw={arm:json.loads(bound_bytes(a.root/arm/'result.json',pin,1<<20))
         for arm,pin in zip(ARMS,a.pins,strict=True)}
    pkg=json.loads(bound_bytes(a.group/'result.json',PACKAGE,1<<20))
    dw=json.loads(bound_bytes(a.mc1/'manifest.json',PACK,1<<20))['matrices']
    fixture=json.loads(bound_bytes(a.fixture,FIXTURE,32768))
    if (pkg['map'],pkg['manifest'],fixture['pack'])!=(MAP,MANIFEST,PACK):raise ValueError('wrong package')
    crc=checksum(a.crc);cases=[]
    for i in (0,1):
        prefix=f'model.layers.{i}.mlp.'
        up,down=prefix+'up_proj',prefix+'down_proj'
        m=pkg['matrices'][up];d=3+i
        cat=LeafIndex(bound_bytes(a.group/(up+'.table'),m['catalog'],m['table_bytes']),
                      m['catalog'],up,MAP,14336)
        ug=CompactReader(a.group,{up:m},checksum=crc);dg=MixedReader(a.mc1,{down:dw[down]},checksum=crc)
        # Pay for both parents once per layer before the three leaf-only replays.
        parents=[]
        for rd,n,level,meta in ((ug,up,2,m),(dg,down,d-1,dw[down])):
            f,h=sizes(meta,level);buf=aligned(h)
            if rd.load(n,level,buf.numpy())!=(level,f,h):raise ValueError('missing ancestry')
            sent,digest=upload(buf)
            if sent!=h:raise ValueError('parent upload mismatch')
            parents.append(dict(file=f,h2d=sent,sha=digest))
        links=ug.receipts[(up,1,m['sha'][1])]
        fd=open_pages(a.group/(up+'.pages'),3584)
        if fd is None:raise ValueError('missing up file')
        try:
            for arm,v in raw.items():
                pages,ids=request(arm,*(v['routes'][f'{i}-{k}']['last'] for k in ('up','down')))
                u=aligned(len(pages)*4096)
                calls=read_selected(fd,memoryview(u.numpy()),pages,cat,links,crc)
                spec=(down,4096,14336,d,dw[down]['sha'][:d])
                parts,spans=fetch(a.leaves/(down+'.mbl1'),spec,fixture['headers'][down],ids,direct=True,checksum=crc)
                addresses=[j for off,size in spans[1:] for j in range(off,off+size,65536)]
                if (set(parts)!=set(ids) or spans[0]!=(0,12288) or
                    addresses!=[12288+j*65536 for j in ids]):raise ValueError('down address witness')
                data=leaf_wire(parts,4096,14336);db=aligned(len(data))
                db.numpy()[:]=np.frombuffer(data,'u1')
                uh,uhash=upload(u);dh,dhash=upload(db)
                # read_selected checks the return length of every preadv before returning.
                actual=(u.numel()+sum(size for _,size in spans),uh+dh)
                if actual!=bill(*ARMS[arm]):raise ValueError('registered bill was not realized')
                cases.append(dict(arm=arm,layer=i,file=[u.numel(),sum(b for _,b in spans)],h2d=[uh,dh],
                     parents=parents,catalog_bytes=m['table_bytes'],up_extents=calls,down_extents=len(spans)-1,
                     up_sha=uhash,down_sha=dhash))
        finally:os.close(fd);ug.close();dg.close()
    write(a.out/'physical.json',dict(scores=control['scores'],gpu=GPU,idle=idle,scope=cg.name,
          peak=int((cg/'memory.peak').read_text()),cases=cases))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','group','mc1','fixture','leaves','crc','out'):p.add_argument(n,type=Path)
    p.add_argument('pins',nargs=3);a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
