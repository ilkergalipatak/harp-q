"""GPU quality oracle: only the derived complete up bank, not the comparator GGUF or targets."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from audit_ffn_floor import read
from harpq import mixtral_wsl as wsl
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.learned_bands import MAPS
from harpq.q4_endpoint_split import midpoint_affine,restore_affine,paid_values
from harpq.v4_prefix import open_frame,HEAD
from harpq.w4_activation import CATALOG
from price_q4_endpoint import GG
from qgroup_study import GPU
from score_split_purchase import network
from score_ffn_floor import run

ARMS=('base','w2-only','w4-only','affine')
ORDERED='0845850cb0bd039d5ee7bdd7f6c71a83c01b2f611804e643241e9f5d5b1f41d5'
DESC='740214776dedf991e2e1ce647ec0b7e5aa2109805ccfeb1bef28f0ef868b2983'

def active(e,n,k):
    w=e.weights[n]
    if not n.endswith('.up_proj') or k=='base':return w
    return [e.affine[0] if k!='w4-only' else w[0],e.affine[1] if k!='w2-only' else w[1]]

def evaluate(a):
    a.phase='affine-screen';a.pin=CATALOG;a.vpin=VBANK
    cat=read(a.overlay/'catalog.json',a.catalog,2<<20);book=bytes.fromhex(DESC)
    if (cat['format'],cat['source'],cat['book'],cat['maps'],cat['ordered'])!=(
            'HQ-Q4K-AFFINE-STUDY-1',GG,DESC,MAPS,ORDERED):raise ValueError('wrong affine bank')
    class Net(network(a,ARMS,{k:((20,60,12,0),True) for k in ARMS},group_width=128,weight_for=active)):
        def __init__(self):
            super().__init__();self.ordered=sha256();self.extra_receipt['affine_catalog']=a.catalog
        def load(self,n,m,base,crc,fit):
            super().load(n,m,base,crc,fit)
            if not n.endswith('.up_proj'):return
            i=int(n.split('.')[2]);z=cat['layers'][str(i)];name=f'price-q4k.layers.{i}.up'
            b=torch.empty((14336,4096),device='cuda');c=torch.empty_like(b);hb=sha256();hc=sha256()
            with (a.overlay/f'L{i:02d}.g0').open('rb') as fb,(a.overlay/f'L{i:02d}.up').open('rb') as fc:
                for k in range(112):
                    u=fb.read(36*4096);v=fc.read(35*4096);hb.update(u);hc.update(v)
                    pu,pv=sha256(u).digest(),sha256(v).digest()
                    if [pu.hex(),pv.hex()]!=z['frames'][k]:raise ValueError('frame digest')
                    self.ordered.update(pu);self.ordered.update(pv);payload=[]
                    for depth,f,root in ((0,u,book),(1,v,pu)):
                        size=int.from_bytes(f[HEAD.size:HEAD.size+4],'little')+4
                        if size>len(f)-HEAD.size:raise ValueError('invalid body')
                        payload.append(open_frame(f,name,128*k,0,depth,book,root,size,crc)[4:])
                    p,child=payload;sl=slice(k*128,(k+1)*128)
                    b[sl]=torch.from_numpy(midpoint_affine(p,2048).reshape(128,4096))
                    c[sl]=torch.from_numpy(paid_values(restore_affine(p,child,2048)).reshape(128,4096))
                if fb.read(1) or fc.read(1) or (hb.hexdigest(),hc.hexdigest())!=(z['g0'],z['up']):
                    raise ValueError('incomplete layer package')
            self.affine=[b[self.inv],c[self.inv]]
            if i==31:
                if self.ordered.hexdigest()!=ORDERED:raise ValueError('different price witness')
                self.extra_receipt['affine_ordered']=ORDERED
    with wsl.gpu_lock(GPU):run(a,Net,ARMS,lambda d:d['format']=='B1-T1-ACT-1',input_pin=CAL_INPUT)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','overlay'):p.add_argument(key,type=Path)
    p.add_argument('catalog');evaluate(p.parse_args())
