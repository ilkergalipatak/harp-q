"""Compare direct CUDA projections with independent NumPy stripe decoding on real weights."""
import argparse
from pathlib import Path
import numpy as np
import torch
from audit_rank_budget import read
from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.b1_reader import Reader,cost
from harpq.ffn_floor import NAMES
from harpq.mistral_packing import native_checksum
from harpq.integrity import sha256_file
from harpq.w2_first import TAGS,decode,length
from native_w2_first import BANK,KERNEL,B1Fused
from qgroup_study import CRC,GPU,write
from score_w2_first import ARMS

@torch.inference_mode()
def run(a):
    cg=cgroup(2);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    if sha256_file(a.lib)!=CRC:raise ValueError('wrong integrity library')
    op=B1Fused(a.kernel);meta=read(a.bank/'manifest.json',BANK)['matrices'];checks={}
    for i,n in enumerate(NAMES[:3]):
        m=meta[n];r,c=m['shape'];stripes=r//128
        x=np.random.default_rng(42106+i).normal(size=(3,c)).astype('f4');tx=torch.from_numpy(x).cuda()
        for arm,(mode,d) in ARMS.items():
            tags=TAGS[mode][:d];reader=Reader(a.bank,{n:m},mode,native_checksum(a.lib))
            try:
                z=np.empty(cost(m,mode,d)[1],'u1')
                if reader.load(n,d,z)!=(d,*cost(m,mode,d)):raise ValueError('wrong prefix acquisition')
            finally:reader.close()
            p=torch.from_numpy(z).cuda();ref=np.empty((3,r),'f8');blocks=[];off=0
            for tag in tags:
                count=length(c,tag)*stripes;blocks.append(z[off:off+count].reshape(stripes,-1));off+=count
            for j in range(stripes):
                w=decode([v[j].tobytes() for v in blocks],mode,c)
                ref[:,128*j:128*(j+1)]=x.astype('f8')@w.astype('f8').T
            for t in (1,3):
                out=op(p,tx[:t].view(1,t,c),r,c,mode,d).cpu().numpy().reshape(t,r)
                y=ref[:t];delta=out-y
                rel=float(np.linalg.norm(delta)/max(np.linalg.norm(y),1e-30))
                scaled=float(abs(delta).max()/max(abs(y).max(),1.))
                if not np.isfinite(out).all() or rel>1e-5 or scaled>2e-4:raise ValueError('kernel oracle '+n+arm)
                checks[f'{n}/{arm}/{t}']=[rel,scaled]
            try:op(p[:-1],tx[:1].view(1,1,c),r,c,mode,d)
            except RuntimeError as e:
                if 'launch failed: 1'!=str(e).split('CUDA ')[-1]:raise
            else:raise ValueError('short buffer accepted')
    write(a.out/'result.json',dict(bank=BANK,b1=KERNEL,checks=checks,gpu=GPU,idle=idle,scope=cg.name,
            host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('bank','kernel','lib','out'):p.add_argument(n,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
