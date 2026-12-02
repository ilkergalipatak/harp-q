"""Physical sparse projection vs FP64 dot of independently decoded + patched real stripes."""
import argparse
from pathlib import Path
import numpy as np
import torch
from audit_rank_budget import read
from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.b1_reader import Reader,cost
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.w2_first import TAGS,length,decode
from harpq.w2_sparse import unpage
from native_w2_first import BANK,KERNEL,SIDE,CORRECT,B1Fused,Exceptions
from qgroup_study import CRC,GPU,write

@torch.inference_mode()
def run(a):
    cg=cgroup(2);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    if sha256_file(a.lib)!=CRC:raise ValueError('wrong CRC')
    op=B1Fused(a.kernel);meta=read(a.bank/'manifest.json',BANK)['matrices']
    pages=Exceptions(a.side,a.correction,torch.device('cuda:0'));checks={}
    for layer in (0,1,31):
        n=f'model.layers.{layer}.mlp.down_proj';m=meta[n];r,c=m['shape'];N=r//128
        raw=bound_bytes(a.side/(n+'.top'),pages.meta[n]['top'],4096);ix,val=unpage(raw,n,BANK,r*c,'top')
        exact=(val.astype('<u4')<<16).view('<f4')
        x=np.random.default_rng(23190+layer).normal(size=(3,c)).astype('f4');tx=torch.from_numpy(x).cuda()
        for mode in ('s','t'):
            reader=Reader(a.bank,{n:m},mode,native_checksum(a.lib));z=np.empty(cost(m,mode,2)[1],'u1')
            try:
                if reader.load(n,2,z)!=(2,*cost(m,mode,2)):raise ValueError('incomplete test matrix')
            finally:reader.close()
            p=torch.from_numpy(z).cuda();ref=np.empty((3,r),'f8');L=length(c,TAGS[mode][0]);border=N*L
            b=z[:border].reshape(N,L);child=z[border:].reshape(N,-1)
            for j in range(N):
                w=decode([b[j].tobytes(),child[j].tobytes()],mode,c);start=j*128*c;ok=(ix>=start)&(ix<start+128*c)
                w.reshape(-1)[ix[ok]-start]=exact[ok];ref[:,128*j:128*(j+1)]=x.astype('f8')@w.astype('f8').T
            for t in (1,3):
                v=tx[:t].view(1,t,c);y=op(p,v,r,c,mode,2);pages.apply(n,p,v,y,r,c,mode,2)
                err=y.cpu().numpy().reshape(t,r)-ref[:t]
                rel=float(np.linalg.norm(err)/max(np.linalg.norm(ref[:t]),1e-30));scaled=float(abs(err).max()/max(abs(ref[:t]).max(),1.))
                if not np.isfinite([rel,scaled]).all() or rel>1e-5 or scaled>2e-4:raise ValueError('sparse projection mismatch')
                checks[f'{layer}/{mode}/{t}']=[rel,scaled]
    if [pages.read,pages.h2d,pages.calls]!=[12288,4608,12]:raise ValueError('reused page billed twice')
    write(a.out/'result.json',dict(bank=BANK,b1=KERNEL,side=SIDE,correction=CORRECT,checks=checks,gpu=GPU,idle=idle,scope=cg.name,
          host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text(),page_bill=[pages.read,pages.h2d]))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('bank','side','kernel','correction','lib','out'):p.add_argument(n,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
