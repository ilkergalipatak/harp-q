"""Offline CUDA vector assignment and independent lookup from compact bytes."""
import numpy as np
import torch


def decode_device(body,r,c,cb,j):
    g=64 if j==0 else 128;k=r*c//g
    z=torch.from_numpy(np.frombuffer(body,'u1').copy()).cuda()
    return (cb[z[2*k:].long()].view(k,g)*z[:2*k].view(torch.float16).float()[:,None]).reshape(r,c)


def encode_device(x,cb,j):
    g=64 if j==0 else 128;groups=x.contiguous().view(-1,g//4,4);ns=(cb*cb).sum(1);ss=[];ii=[]
    for v in groups.split(512):
        dots=(2*v.reshape(-1,4)@cb.T).view(len(v),g//4,256)
        sc=v.square().mean((1,2)).sqrt()
        for it in range(3):
            sc=sc.clamp(0,65504).half().float()
            idx=(dots-sc[:,None,None]*ns).argmax(2)
            if it!=2:
                q=cb[idx];sc=(v*q).sum((1,2))/q.square().sum((1,2)).clamp_min(1e-30)
        ss.append(sc.half());ii.append(idx.byte())
    scales=torch.cat(ss);codes=torch.cat(ii)
    decoded=(cb[codes.long()].view(len(scales),g)*scales.float()[:,None]).reshape_as(x)
    return scales.cpu().numpy().tobytes()+codes.cpu().numpy().tobytes(),decoded
