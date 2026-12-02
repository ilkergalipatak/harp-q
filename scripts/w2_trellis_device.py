"""Offline assignment; inference decode requires only the preceding byte within the group."""
import torch
import numpy as np


def decode_parent(body,r,c,cb,*,column=False):
    z=torch.from_numpy(np.frombuffer(body,'u1').copy()).cuda()
    if column:
        if (r,c)!=(4096,128):raise ValueError('invalid column')
        blocks=z.reshape(32,-1);sc=blocks[:,:512].contiguous();ids=blocks[:,512:].contiguous()
    else:
        n=r*c//64;sc=z[:2*n];ids=z[2*n:]
    ix=ids.reshape(-1,16).long();state=torch.zeros_like(ix);state[:,1:]=ix[:,:-1]%2
    return (cb[state,ix].reshape(-1,64)*sc.view(torch.float16).float().reshape(-1,1)).reshape(r,c)


def encode(x,cb,*,witness=None):
    groups=x.contiguous().view(-1,16,4)
    norm=cb.square().sum(-1);bins=torch.arange(2,device=x.device);body=[];scales=[];terms=[]
    for v in groups.split(4096):
        n=len(v);row=torch.arange(n,device=x.device)
        dots=(2*v.reshape(-1,4)@cb.reshape(512,4).T).reshape(n,16,2,256)
        scale=v.square().mean((1,2)).sqrt()
        for it in range(3):
            scale=scale.clamp(0,65504).half().float()
            score=(dots-scale[:,None,None,None]*norm).reshape(n,16,2,128,2)
            val,ix=score.max(3);ix=(2*ix+bins).byte()
            best=torch.zeros(n,2,dtype=torch.float64,device=x.device);best[:,1]=-torch.inf;back=[]
            for t in range(16):
                best,p=(best[:,:,None]+val[:,t]).max(1);back.append(p)
            state=best.argmax(1);indices=[];values=[]
            for t in reversed(range(16)):
                p=back[t][row,state];j=ix[row,t,p,state].long()
                indices.append(j.byte());values.append(cb[p,j]);state=p
            ids=torch.stack(indices[::-1],1);rep=torch.stack(values[::-1],1)
            if it!=2:scale=(v*rep).sum((1,2))/rep.square().sum((1,2)).clamp_min(1e-30)
        if witness is not None:witness(val,ix,ids)
        scales.append(scale.half());body.append(ids);terms.append(rep*scale[:,None,None])
    raw=torch.cat(scales).cpu().numpy().tobytes()+torch.cat(body).cpu().numpy().tobytes()
    return raw,torch.cat(terms).reshape_as(x)
