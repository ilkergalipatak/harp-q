"""Use real trained route IDs to move synthetic, correctly sized W4 packets SSD -> RAM -> GPU."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess

import numpy as np
from budget_scope import cold_private, read_bytes, save
from embedding_row_pilot import require
from harpq.chunk_codec import plan_chunks
from harpq.integrity import sha256_file
from harpq.matrix_codec import encode_stage_payload
from harpq.quantization import ProgressiveStage
from harpq.router_bundle import ExpertSeats, count_stream, packet_price
from mlp_stream_pilot import read
from replay_sage_routes import SOURCE, inputs

PROOF='6af0e7e02ae02109cbfb5c958f7148971035441bc983eb022bbecb1c9285ed79'


def records():
    return [(s,c) for shape in ((512,2048),(512,2048),(2048,512))
            for s in range(2) for c in plan_chunks(shape).chunks()]


def bank(path,price):
    rng=np.random.default_rng(20261126);digests=[];chunks=records()
    with path.open('xb') as f:
        for _ in range(256):
            hashed=sha256()
            for s,c in chunks:
                stage=ProgressiveStage(rng.integers(0,256,c.code_bytes,dtype=np.uint8),
                                       np.full(c.scale_shape,1/(s+1),dtype='<f2'))
                v=encode_stage_payload(stage,s);require(len(v)==c.logical_bytes,'wrong record')
                hashed.update(v);f.write(v);f.write(bytes(c.physical_bytes-len(v)))
            digests.append(hashed.hexdigest())
        f.flush();os.fsync(f.fileno())
    require(path.stat().st_size==price['aligned']*256 and len(set(digests))==256,'bank incomplete')
    return digests


def run_case(path,price,hashes,rows,gpu,ram,protect):
    import torch
    dev=ExpertSeats(gpu);host=ExpertSeats(ram)
    size=price['aligned'];width=price['logical'];chunks=records()
    offsets=[];po=lo=0
    for _,c in chunks:
        offsets.append((po,lo,c.logical_bytes));po+=c.physical_bytes;lo+=c.logical_bytes
    require((po,lo)==(size,width),'wrong copy layout')
    buf=torch.empty(size*ram+4095,dtype=torch.uint8,pin_memory=True)
    start=(-buf.data_ptr())%4096;h=buf[start:start+ram*size].view(ram,size)
    d=torch.empty((gpu,width),dtype=torch.uint8,device='cuda')
    require(h.is_pinned() and h.data_ptr()%4096==0,'bad host alignment')
    views=[memoryview(t.numpy()) for t in h]
    pages=cold_private(path.parent,[path])
    copies=reads=logical=aligned=checked=0;digest=sha256()
    fd=os.open(path,os.O_RDONLY|os.O_DIRECT)
    try:
        before=read_bytes()
        for ids in rows.tolist():
            hs=host.token(ids,protect);ds=dev.token(ids,protect)
            for e,(si,hm),(di,dm) in zip(ids,hs,ds,strict=True):
                require(not hm or dm,'GPU must be inclusive in RAM')
                if hm:
                    n=os.preadv(fd,[views[si]],e*size)
                    require(n==size,'short direct read');reads+=1;aligned+=n
                if dm:
                    for phys,wire,n in offsets:
                        d[di,wire:wire+n].copy_(h[si,phys:phys+n],non_blocking=True)
                        copies+=1;logical+=n
            # No pinned slot recycling across an unfinished copy. D2H is outside the H2D count.
            torch.cuda.synchronize()
            for e,(di,_) in zip(ids,ds,strict=True):
                got=sha256(memoryview(d[di].cpu().numpy())).hexdigest()
                require(got==hashes[e],'GPU expert contents differ');digest.update(bytes.fromhex(got));checked+=1
        kernel=read_bytes()-before
    finally:os.close(fd)
    ref=count_stream(rows,256,(gpu,ram))['protected_misses' if protect else 'serial_misses']
    require((reads,aligned,copies,logical,checked)==(ref[1],size*ref[1],price['packets']*ref[0],
            width*ref[0],rows.size) and kernel>=aligned,'measured counts disagree with trace')
    return dict(gpu=gpu,ram=ram,protected=protect,direct_calls=reads,direct_bytes=aligned,
                h2d_copies=copies,h2d_bytes=logical,block_read_bytes=kernel,checked_experts=checked,
                digest=digest.hexdigest(),cold_pages=pages)


def run(a):
    import torch
    require(sha256_file(a.proof)==PROOF and read(a.proof)['advance'],'no replay gate')
    z,items=inputs(a.trace);rows=z[0,:32,0]
    require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
            text=True).strip() and torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong or busy GPU')
    a.out.mkdir(mode=0o700);path=a.out/'synthetic-experts.w4';price=packet_price(2048,512)
    hashes=bank(path,price);bank_sha=sha256_file(path)
    torch.empty(1,dtype=torch.uint8,device='cuda').cpu();torch.cuda.synchronize()
    cases=[]
    with torch.inference_mode():
        for gpu,ram,protect in ((8,32,False),(8,32,True),(16,64,True),(16,64,False)):
            case=run_case(path,price,hashes,rows,gpu,ram,protect);cases.append(case);print(case,flush=True)
    require(len({c['digest'] for c in cases})==1,'different expert sequence')
    save(a.out/'audit.json',dict(proof=PROOF,trace=SOURCE,bank=bank_sha,bank_bytes=path.stat().st_size,
        price=price,request=items[0],positions=[items[0]['first'],items[0]['first']+31],layer=0,
        cases=cases,kind='O_DIRECT-preadv-pinned-to-CUDA-synthetic-packets',device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),cuda=torch.version.cuda))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('trace','proof','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
