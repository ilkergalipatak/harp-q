"""Score B1 bytes, not floating-point encoder centroids. No BF16 FFN source visible."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from harpq import mixtral_wsl as wsl
from harpq.ffn_floor import NAMES
from harpq.mistral_spec import SHARDS
from harpq.w2_first import TAGS,decode,size,unwrap,role_arm
from qgroup_study import GPU
from score_ffn_floor import Layer,run

ARMS={'s2':('s',1),'g2':('g',1),'s4':('s',2),'g4':('g',2),
      't4':('t',2),'t6':('t',3),'t8':('t',4)}
ORDER=('s0','s1','g0','g1','t1','t2','t3')
PARENT={'s0':None,'s1':'s0','g0':None,'g1':'g0','t1':'g0','t2':'t1','t3':'t2'}
HYBRIDS=tuple(f'{base}-{role}' for base in ('s4','g4') for role in ('gate','up','down'))

def validate(doc):
    return doc['format']=='HQBF0001' and doc['shards']=={n:h for n,(_,h) in SHARDS.items()}

def expand(parts,mode,c,shifts):
    def digit(z):return ((z[-32*c:,None]>>shifts)&3).reshape(c,128)
    def half(z,off=0):return z[off:off+2*c].view(torch.float16).float()[:,None]
    a=half(parts[0]);b=3*a if mode=='s' else half(parts[0],2*c)
    k=digit(parts[0]);hi=(k&1)!=0;sg=torch.where(k>=2,-1.,1.)
    y=sg*torch.where(hi,b,a)
    if len(parts)>1:
        z=parts[1];t=(a+b)*.5;cb=z[:32].view(torch.float32).view(2,4);idx=digit(z).long()
        span=(half(z,32)-t).clamp_min(0) if mode=='t' else b-t
        y=sg*torch.where(hi,t+span*cb[1,idx],t*cb[0,idx])
    for z in parts[2:]:y+=half(z)*(digit(z).float()-1)
    return y.reshape(128,c)

def make_layer(bank,hybrid=False):
    endpoints={k:ARMS[k] for k in ('s4','g4')} if hybrid else ARMS
    order=ORDER[:4] if hybrid else ORDER
    class BankLayer(Layer):
        def __init__(self):
            super().__init__();self.routes={k:{} for k in (HYBRIDS if hybrid else ARMS)}
        def load(self,n,m,root,crc,fit):
            if n not in fit:return super().load(n,m,root,crc,fit)
            meta=fit[n];r,c=m['shape']
            if meta['shape']!=m['shape'] or meta['sizes']!={k:r//128*size(c,k) for k in ORDER}:raise ValueError('matrix mismatch')
            w={k:torch.empty((r,c),device='cuda') for k in endpoints};h={k:sha256() for k in order}
            with ExitStack() as st:
                files={k:st.enter_context((bank/(n+'.'+k)).open('rb')) for k in order}
                for row in range(0,r,128):
                    ancestors={None:bytes(32)};parts={};dev={}
                    for tag in order:
                        f=files[tag].read(size(c,tag));h[tag].update(f)
                        body=unwrap(f,n,row,c,tag,ancestors[PARENT[tag]],crc)
                        ancestors[tag]=sha256(f).digest();parts[tag]=body
                        dev[tag]=torch.from_numpy(np.frombuffer(body,'u1').copy()).cuda()
                    for arm,(mode,d) in endpoints.items():
                        tags=TAGS[mode][:d];y=expand([dev[k] for k in tags],mode,c,self.shifts)
                        if not row and n in NAMES[:3] and not np.array_equal(y.cpu().numpy(),decode([parts[k] for k in tags],mode,c)):
                            raise ValueError('independent host decoder mismatch '+arm)
                        w[arm][row:row+128].copy_(y)
                if any(f.read(1) for f in files.values()) or any(z.hexdigest()!=meta['sha'][k] for k,z in h.items()):
                    raise ValueError('stage file identity')
            self.weights[n]=w;self.proof[n]=sum(meta['sizes'][k] for k in order)
        def linear(self,n,x,arm):
            w=self.weights[n]
            if 'attn' in w:return torch.nn.functional.linear(x,w['attn'])
            chosen=role_arm(arm,n) if hybrid else arm
            self.routes[arm][n]=chosen if hybrid else ARMS[arm][1]
            return torch.nn.functional.linear(x,w[chosen])
    return BankLayer

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out'):p.add_argument(n,type=Path)
    p.add_argument('pin');p.add_argument('--hybrid',action='store_true');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a,make_layer(a.fit.parent,a.hybrid),HYBRIDS if a.hybrid else ARMS,validate)
