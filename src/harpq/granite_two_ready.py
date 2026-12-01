"""Which expert stage bytes were independently needed by both ready lanes?"""
import numpy as np


def duplicate_bytes(routes,sorted_tiers,base,refine):
    r,t=np.asarray(routes),np.asarray(sorted_tiers)
    if (r.ndim!=4 or r.shape[0]!=2 or r.shape[-1]!=8 or t.shape!=r.shape or
            r.dtype.kind not in 'iu' or r.min()<0 or r.max()>=32 or not np.isin(t,(0,1,2)).all()):
        raise ValueError('invalid paired routes or tier traces')
    ids=np.sort(r.astype('i4'),axis=-1)
    if np.any(np.diff(ids,axis=-1)==0):raise ValueError('repeated expert')
    top=(ids==r[...,:1])|(ids==r[...,1:2]);same=ids[0,...,:,None]==ids[1,...,None,:]
    def intersect(mask):return int((same&mask[0,...,:,None]&mask[1,...,None,:]).sum())
    high=intersect(top);serial=[];duplicate=[]
    for j,wanted in enumerate((t==0,t!=1)):
        duplicate.append(intersect(wanted)*base[j]+high*refine[j])
        serial.append(int(wanted.sum())*base[j]+int(top.sum())*refine[j])
    return dict(sites=int(np.prod(r.shape[1:3])),shared=int(same.sum()),shared_top2=high,
                duplicate=duplicate,serial=serial)
