"""A one-direction activation-weighted correction, trained or measured on a fixed half-fill trajectory."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear
from harpq.k_rank import canonical,encode_pair,decode_pair
from harpq.lazy_experts import bound_bytes
from harpq.integrity import sha256_file
from run_k_fill import run,Engine,GPU,wsl

SEAL='b5644d7b32a43e79dd5d1370920d489a3b8d3a1fc27cb8a6c4addb7d2d485061'


def spectrum(residual,vector):
    e=residual.double();smaller_output=e.shape[1]<=e.shape[0]
    gram=(e.T@e if smaller_output else e@e.T).cpu().numpy()
    if vector:
        s,q=np.linalg.eigh(gram);u=q[:,-1]
        if not smaller_output:u=(e.T@torch.from_numpy(u.copy()).to(e.device)).cpu().numpy()
        u=canonical(u);u=u/np.linalg.norm(u)
    else:s=np.linalg.eigvalsh(gram);u=None
    energy=float(e.square().sum())
    if (not np.isfinite(s).all() or energy<=0 or s.min() < -energy*1e-10 or
            abs(s.sum()-energy)>energy*1e-9):raise ValueError('incorrect residual spectrum')
    return np.maximum(s[::-1],0),u


class Rank(Engine):
    def __init__(self,*args):
        super().__init__(*args);self.details={}

    def linear(self,name,x,mode):
        n=self.mapping[name]
        if n not in self.drop or mode=='full':return super().linear(name,x,'full')
        if mode=='base':return linear(x,self.matrix(n,2))
        mat=self.matrix(n,2,row_offset=-.5);y=linear(x,mat)
        if mode=='half':return y
        meta=self.index[n];parent=meta['sha'][1];r,c=meta['shape'];dest=self.out/(n+'.krank')
        if mode in ('fit','probe'):
            d=self.matrix(n,3)-mat
            residual=linear(x,d);e=residual.flatten(0,-2)
            s,u=spectrum(e,mode=='fit');info={'spectrum':s}
            if mode=='fit':
                v=(d.double().T@torch.from_numpy(u.copy()).to(d.device)).cpu().numpy()
                pair=encode_pair(n,parent,u.astype('<f2'),v.astype('<f2'))
                with dest.open('xb') as f:f.write(pair)
                self.coeff[n]=sha256_file(dest)
        if mode in ('probe','learned'):
            side=self.fit/(n+'.krank')
            if not side.exists():
                if mode=='probe':raise ValueError('missing direction in probe')
                return y
            pair=bound_bytes(side,self.coeff[n],65536)
        a,b=decode_pair(pair,n,parent,r,c)
        ga,gb=[torch.from_numpy(z).cuda() for z in (a,b)]
        corr=(x@gb.float()).unsqueeze(-1)*ga.float()
        if mode in ('probe','learned'):self.side.append([n,len(pair),ga.nbytes+gb.nbytes])
        if mode=='learned':return y+corr
        # A second route evaluates the squared error using E·u, xv and ||u||², without subtracting tensors.
        z=residual.double();coef=(x@gb.float()).double();avec=ga.double()
        before=z.square().sum((1,2));after=(z-corr.double()).square().sum((1,2))
        formula=before-2*((z@avec)*coef).sum(1)+avec.square().sum()*coef.square().sum(1)
        if not torch.allclose(formula,after,rtol=1e-6,atol=1e-10):raise ValueError('mismatched rank residual')
        info.update(before=before.cpu().numpy(),after=after.cpu().numpy(),formula=formula.cpu().numpy())
        receipt=self.out/(n+'.npz')
        with receipt.open('xb') as f:np.savez(f,**info)
        self.details[n]=sha256_file(receipt)
        return y


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('fit','probe','base','half','learned','full'))
    for n in ('parent','packs','panels','cert','policy','lib','fit','out'):p.add_argument(n,type=Path)
    p.add_argument('hidden',nargs=3,type=Path);p.add_argument('--fit-sha');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a,Rank,SEAL)
