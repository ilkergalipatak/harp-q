"""Score the rotated up overlay against both unmodified, independently reproducible controls."""
import argparse
from hashlib import sha256
from pathlib import Path
import torch
from audit_ffn_floor import read
from harpq import mixtral_wsl as wsl
from harpq.block_codec_fit import INPUT as FIT_INPUT
from harpq.channel_bands import LEAF
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import MAPS
from harpq.mistral_spec import SHARDS
from harpq.rotated_up import descriptor,hadamard,open_descriptor
from harpq.split_purchase import INPUT_C
from harpq.v4_prefix import BOOK,open_frame
from harpq.v4_language_map import FIRST,LAST,CAT,ARMS as SINGLE
from harpq.w4_activation import CATALOG
from pack_rotated_up import rotate
from qgroup_study import GPU
from score_ffn_floor import run
from score_learned_bands import dev
from score_split_purchase import network
from v4_device import decode_device

ARMS=('base','funded','rot')
UNPAID=('base','parent-only','child-only','scale')


def endpoints(e,n,k):
    w=e.weights[n]
    if not n.endswith('.up_proj'):return w
    if getattr(e,'bits',None) is not None:
        return e.overlay if (e.bits[k]>>int(n.split('.')[2]))&1 else w
    # The diagnostic crosses select complete, independently authenticated matrices.
    if k in ('scale','gram','rot','schur'):return e.overlay
    if k=='parent-only':return [e.overlay[0],w[1]]
    if k=='child-only':return [w[0],e.overlay[1]]
    return w


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','overlay'):p.add_argument(n,type=Path)
    p.add_argument('overlay_pin');group=p.add_mutually_exclusive_group()
    group.add_argument('--gram',choices=('gram-screen','gram-confirm'));group.add_argument('--unpaid',choices=('unpaid-screen','unpaid-confirm'))
    group.add_argument('--schur',choices=('schur-screen','schur-confirm','map-fit','map-hold','map-pair-fit','map-pair-hold','map-screen','map-confirm'))
    p.add_argument('--bits',type=int)
    a=p.parse_args();ordinary=a.gram or a.unpaid or a.schur
    a.phase=ordinary or 'rotated-screen';a.pin=CATALOG;a.vpin=VBANK
    root=bytes.fromhex(BOOK) if ordinary else sha256(descriptor()).digest()
    cat=read(a.overlay/'catalog.json',a.overlay_pin,2<<20)
    if (cat['format'],cat['parent'],cat['book'],cat['map'],cat['shards'])!=(
        'HQSCUP01' if a.schur else 'HQUSUP01' if a.unpaid else 'HQGMUP01' if a.gram else 'HQRUP001',VBANK,BOOK,MAPS,{k:v[1] for k,v in SHARDS.items()}):raise ValueError('overlay identity')
    if not ordinary and cat['rotation']!=root.hex():raise ValueError('wrong rotation')
    if (a.unpaid or a.schur) and cat['inputs']!=FIT_INPUT:raise ValueError('wrong fit input')
    arms=(*UNPAID[:-1],'schur') if a.schur else UNPAID if a.unpaid else ('base','gram') if a.gram else ARMS
    bits=None;pin=INPUT_C if a.phase.endswith('-confirm') else CAL_INPUT;rows=64
    if a.schur and a.phase.startswith('map-'):
        if a.overlay_pin!=CAT:raise ValueError('wrong frozen candidate')
        if a.phase in ('map-fit','map-pair-fit') and a.bits is None:
            bits={'base':0,**{k:1<<i for i,k in enumerate(SINGLE)}};pin=FIRST;rows=16
        elif a.phase not in ('map-fit','map-pair-fit') and a.bits is not None and 0<a.bits<1<<32 and a.bits.bit_count()<=4:
            bits={'base':0,'frozen':a.bits}
            if a.phase in ('map-hold','map-pair-hold'):pin=LAST;rows=16
        else:raise ValueError('invalid frozen layer selector')
        arms=tuple(bits)
    elif a.bits is not None:raise ValueError('unexpected mask')
    with wsl.gpu_lock(GPU):
        q={k:((20,60,12 if k=='base' or ordinary else 11,0),True) for k in arms}
        class Net(network(a,arms,q,group_width=128,weight_for=endpoints)):
            def __init__(self):
                super().__init__()
                self.bits=bits
                if bits is not None:self.extra_receipt['layer_masks']=bits
                if a.phase.startswith('map-pair-'):self.extra_receipt['rows']=dict(unique=16,executed=32)
                self.extra_receipt['overlay']=a.overlay_pin
                if a.gram:self.extra_receipt['gram_fit']=cat['gram_fit']
                elif not ordinary:
                    self.sign=dev(open_descriptor(bound_bytes(a.overlay/'rotation.page',root.hex(),4096)).astype('f4'))
                    self.h=dev(hadamard().astype('f4'));self.extra_receipt['rotation']=root.hex()
            def load(self,n,m,base,crc,fit):
                super().load(n,m,base,crc,fit)
                if not n.endswith('.up_proj'):return
                i=int(n.split('.')[2]);z=cat['layers'][str(i)];path=f'L{i:02d}';size=z['base_bytes']//112
                if z['base_bytes']!=self.proof[n] or z['child_bytes']!=112*LEAF:raise ValueError('packet geometry')
                b=torch.empty(14336,4096,device='cuda');c=torch.empty_like(b);hb=sha256();hc=sha256()
                with (a.overlay/(path+'.g0')).open('rb') as fb,(a.overlay/(path+'.up')).open('rb') as fc:
                    for k in range(112):
                        sl=slice(128*k,128*(k+1));u=fb.read(size);v=fc.read(LEAF);hb.update(u);hc.update(v)
                        ph=sha256(u).digest()
                        if ph.hex()!=z['parents'][k] or sha256(v).hexdigest()!=z['leaves'][k]:raise ValueError('different stripe')
                        x=open_frame(u,n,128*k,0,0,root,root,36*4096,crc)
                        y=open_frame(v,n,128*k,0,1,root,ph,34*4096,crc)
                        b[sl]=decode_device(x,128,4096,self.cb,0);c[sl]=b[sl]+decode_device(y,128,4096,self.cb,1)
                    if fb.read(1) or fc.read(1) or (hb.hexdigest(),hc.hexdigest())!=(z['g0'],z['child']):
                        raise ValueError('incomplete overlay')
                self.overlay=[b[self.inv],c[self.inv]]
            def linear(self,n,x,k):
                if k=='rot' and n.endswith('.up_proj'):
                    i=int(n.split('.')[2]);self.witness[f'L{i:02d}_unrotated']=x[0,16].cpu().numpy().copy()
                    x=rotate(x,self.sign[i],self.h)
                return super().linear(n,x,k)
        run(a,Net,arms,lambda d:d['format']=='B1-T1-ACT-1',input_pin=pin,input_rows=rows,repeat_half=a.phase.startswith('map-pair-'))
