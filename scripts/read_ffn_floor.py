"""One real width-one projection per FFN matrix. Only elected W4 frames are opened for pread."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import mmap
import os
from pathlib import Path
import numpy as np
import torch
from audit_rank_budget import MANIFEST,read
from budget_scope import cgroup, read_bytes
from harpq import mixtral_wsl as wsl
from harpq.anchor_packets import decode_stripe,read_matrix,frame_size
from harpq.ffn_floor import NAMES,base_decode,select_rows,open_selected
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from qgroup_study import GPU,CRC,write

@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    rec=read(a.quality/'result.json',a.pin,1<<20);fit=read(a.fit,rec['fit'],3<<20)['matrices']
    ix=read(a.pack/'manifest.json',MANIFEST)['matrices']
    if sha256_file(a.lib)!=CRC or set(fit)!=set(NAMES):raise ValueError('wrong physical assets')
    crc=native_checksum(a.lib);receipts={};arrays={}
    with np.load(BytesIO(bound_bytes(a.quality/'witness.npz',rec['witness'],32<<20)),allow_pickle=False) as data:
        for k,n in enumerate(NAMES):
            m=ix[n];r,c=m['shape'];v=data[f'x{k}'];x=torch.from_numpy(v).cuda()
            weights=torch.empty((r,c),device='cuda');parents=[];base_cost=0
            for row,p,cost in read_matrix(a.pack,n,m,1,crc):
                if sha256(p[0]).hexdigest()!=fit[n]['hashes'][row//128][0]:raise ValueError('unbound W2')
                weights[row:row+128].copy_(torch.from_numpy(base_decode(p[0],c,fit[n]['c'])))
                parents.append(p[0]);base_cost+=cost
            b=torch.mv(weights,x).cpu().numpy();del weights
            ids=select_rows(b,'energy',k//3);y=b.copy();records=[]
            size=frame_size(c,1)
            with ExitStack() as stack:
                fd=os.open(a.pack/f'{n}.1',os.O_RDONLY|os.O_DIRECT|os.O_NOFOLLOW);stack.callback(os.close,fd)
                if os.fstat(fd).st_size!=m['size'][1]:raise ValueError('wrong suffix length')
                mm=stack.enter_context(mmap.mmap(-1,size));mv=memoryview(mm);stack.callback(mv.release)
                io=read_bytes()
                for j in ids:
                    off=j*size;got=os.preadv(fd,[mv],off)
                    if got!=size:raise OSError('short optional frame')
                    parent=parents[j];key=fit[n]['hashes'][j];body=open_selected(bytes(mv),n,128*j,c,parent,key,crc)
                    w=torch.from_numpy(decode_stripe((parent,body),c)).cuda()
                    y[128*j:128*(j+1)]=torch.mv(w,x).cpu().numpy();records.append([j,off,got,key[1]])
                guest=read_bytes()-io
            arrays['b'+str(k)]=b;arrays['y'+str(k)]=y
            receipts[n]=dict(base=base_cost,optional=records,guest=guest)
    f=a.out/'replay.npz'
    with f.open('xb') as o:np.savez_compressed(o,**arrays)
    write(a.out/'result.json',dict(gpu=GPU,idle=idle,scope=cg.name,host_peak=int((cg/'memory.peak').read_text()),
          events=(cg/'memory.events').read_text(),quality=a.pin,data=sha256_file(f),receipts=receipts))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('quality','pack','lib','fit','out'):p.add_argument(n,type=Path)
    p.add_argument('pin');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
