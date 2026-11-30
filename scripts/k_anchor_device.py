"""Development oracle: upload only packed planes, expand one projection at a time."""
from hashlib import sha256
import numpy as np
import torch
from harpq.k_anchor import get, WIDTH


def expand(kind, arrays, delta=None):
    if delta is not None and (kind!='Q6_K' or len(arrays)!=2):
        raise ValueError('fractional fill requires the two-plane Q6 prefix')
    first=arrays[0];n=len(first);i=int(kind=='Q6_K')
    def unfold(x):
        return torch.stack((x&0x33,(x>>2)&0x33),-1).reshape(n,128)
    if len(arrays)<=i:q=torch.full((n,128),0x88,device=first.device,dtype=torch.uint8)
    else:q=(unfold(arrays[i][:,-64:])<<2) | (unfold(arrays[i+1]) if i+1<len(arrays) else 0x22)
    if not i:
        dm=first[:,:4].contiguous().view(torch.float16).float()
        a,b,c=first[:,4:8],first[:,8:12],first[:,12:16]
        scales=torch.cat((a&63,(c&15)|((a>>6)<<4)),1)
        mins=torch.cat((b&63,(c>>4)|((b>>6)<<4)),1)
        q=q.reshape(n,4,32);q=torch.stack((q&15,q>>4),2).reshape(n,8,32)
        return (dm[:,0:1]*scales)[:,:,None]*q-(dm[:,1:2]*mins)[:,:,None]
    d=first[:,-2:].contiguous().view(torch.float16).float()
    scales=first[:,64:80].view(torch.int8)
    h=first[:,:64].reshape(n,2,32);q=q.reshape(n,2,64)
    low=(q[:,:,:32]&15,q[:,:,32:]&15,q[:,:,:32]>>4,q[:,:,32:]>>4)
    code=torch.stack([v|(((h>>(2*j))&3)<<4) for j,v in enumerate(low)],2)
    centered=code.reshape(n,16,16).int()-32
    if delta is not None:centered=centered+delta
    return (d*scales)[:,:,None]*centered


class Engine:
    def __init__(self,root,index,mapping,checksum):
        self.root,self.index,self.mapping,self.crc=root,index,mapping,checksum
        self.reset()

    def reset(self):
        self.traffic=[]; self.witness={}

    def planes(self,name,depth):
        m=self.index[name];kind=m['kind']
        parts,size=get(self.root,name,m,depth,self.crc)
        if len(parts)!=depth:raise ValueError('unexpected truncated prefix in measurement')
        v=[torch.from_numpy(np.frombuffer(p,'u1').copy()).cuda().reshape(-1,w)
           for p,w in zip(parts,WIDTH[kind])]
        self.traffic.append([name,depth,size,sum(map(len,parts))])
        return v

    def matrix(self,name,depth,certify=False,*,row_offset=None):
        m=self.index[name];r,c=m['shape'];kind=m['kind']
        if row_offset is not None and (certify or kind!='Q6_K' or depth!=2 or
                (not isinstance(row_offset,float) and row_offset.shape!=(r,))):
            raise ValueError('unexpected row offsets')
        v=self.planes(name,depth)
        w=torch.empty((r,c),device='cuda',dtype=torch.float32)
        h=sha256() if certify else None
        for j in range(0,r,128):
            off=j*c//256;length=128*c//256
            beta=row_offset
            if beta is not None and not isinstance(beta,float):
                beta=beta[j:j+128].float().repeat_interleave(c//256).reshape(-1,1,1)
            z=expand(kind,[p[off:off+length] for p in v],beta).reshape(128,c)
            w[j:j+128].copy_(z)
            if h:
                host=z.cpu().numpy();host[host==0]=0;h.update(host)
        if h:
            if h.hexdigest()!=m['float32'][depth-1]:raise ValueError('GGML FP32 mismatch: '+name+':'+str(depth))
            self.witness[f'{name}/{depth}']=h.hexdigest()
        return w

    def linear(self,name,x,arm):
        key=self.mapping[name];m=self.index[key]
        depth=len(WIDTH[m['kind']]) if arm=='full' else 2
        clock=getattr(self,"prompt_clock",None)
        if clock is None:
            y=torch.nn.functional.linear(x,self.matrix(key,depth))
        else:
            y=clock.linear(key,x,self.matrix(key,depth))
        # b6000 HF->GGUF interleaves head coordinates for rotary Q and K.
        if '.attn_q.' in key or '.attn_k.' in key:
            return y.reshape(*y.shape[:-1],-1,64,2).transpose(-1,-2).reshape_as(y)
        return y
