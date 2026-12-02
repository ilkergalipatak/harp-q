"""Independent blind decode of the V4 bank into dense language-oracle endpoints."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear,silu
from audit_ffn_floor import INPUT,read
from harpq import mixtral_wsl as wsl
from harpq.anchor_packets import read_matrix,decode_stripe
from harpq.channel_bands import LEAF,split_bundle
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import MAPS,GATE_INPUT,decode_map
from harpq.midpoint_base import SELECT
from harpq.mistral_spec import SHARDS
from harpq.v4_prefix import BOOK,HEAD,column_body,decode_body,open_frame,open_table
from harpq.w2_sparse import unpage
from harpq.w4_activation import CATALOG
from native_w2_first import BANK,SIDE
from qgroup_study import GPU
from score_ffn_floor import run
from score_learned_bands import dev
from score_mistral_anchor import PacketLinear
from score_w4_tiers import family
from v4_device import decode_device
from harpq import w2_trellis as tc
from w2_trellis_device import decode_parent


def base_frames(root,n,r,c,pin,book,cb,crc,dual=None):
    parts=[];hs=[];mat=torch.empty(r,c,device='cuda');digest=sha256()
    size=(HEAD.size+36*c+4095)//4096*4096
    with (root/(n+'.g0')).open('rb') as f:
        for row in range(0,r,128):
            raw=f.read(size);digest.update(raw);body=open_frame(raw,n,row,0,0,book,book,36*c,crc)
            parts.append(body);hs.append(sha256(raw).digest())
            mat[row:row+128]=decode_device(body,128,c,cb,0) if dual is None else decode_parent(body,128,c,dual)
        if f.read(1) or digest.hexdigest()!=pin:raise ValueError('V4 parent file identity')
    return mat,parts,hs


def decode_column(body,cb,j):
    z=dev(np.frombuffer(body,'u1')).reshape(32,-1);g=128 if j else 64;at=2*128*128//g
    sc=z[:,:at].contiguous().view(torch.float16).float().reshape(-1,1)
    return (cb[z[:,at:].long()].reshape(-1,g)*sc).reshape(4096,128)


def engine(a):
    cat=read(a.vbank/'catalog.json',a.vpin,2<<20);maps=read(a.maps/'manifest.json',MAPS)['maps']
    sx=read(a.side/'manifest.json',SIDE)['matrices'];trellis=getattr(a,'trellis',False)
    bid=tc.BOOK if trellis else BOOK;book=bytes.fromhex(bid)
    if (cat['book'],cat['maps'],cat['format'],cat['shards'])!=(bid,MAPS,'HQTCBANK1' if trellis else 'HQV4BANK1',{n:v[1] for n,v in SHARDS.items()}):
        raise ValueError('V4 catalog identity')
    table=(tc.open_descriptor if trellis else open_table)(bound_bytes(a.vbank/'table.page',bid,4096))
    class E(family(a.bank,a.side,a.fit.parent)):
        def __init__(self):
            super().__init__();self.routes={'v4':{}};self.cb=dev(table.astype('f4'))
            self.dual=dev(tc.books(table)) if trellis else None
            self.extra_receipt=dict(vbank=a.vpin,book=bid,maps=MAPS);self.witness={}
        def load(self,n,m,root,crc,fit):
            r,c=m['shape']
            if n.endswith('gate_proj'):return super().load(n,m,root,crc,fit)
            if n not in fit:
                w=torch.empty(r,c,device='cuda');total=0
                for row,parts,z in read_matrix(root,n,m,3,crc):
                    if len(parts)!=3:raise ValueError('W6 attention unavailable')
                    y=PacketLinear.expand(self,parts,c);w[row:row+128]=y;total+=z
                    if not row and not np.array_equal(y.cpu().numpy(),decode_stripe(parts,c)):raise ValueError('attention')
                if total!=sum(m['size'][:3]):raise ValueError('attention bytes')
                self.weights[n]=w;self.proof[n]=total;return
            i=int(n.split('.')[2]);cm=cat['layers'][str(i)]
            up=n.endswith('up_proj');role='up' if up else 'down';name=f'L{i:02d}.coact'
            if cm['map']!=maps[name]:raise ValueError('map identity')
            mat,parts,hs=base_frames(a.vbank,n,r,c,cm[role],book,self.cb,crc,self.dual)
            self.proof[n]=cm[role+'_bytes']
            if up:
                self.perm=dev(decode_map(bound_bytes(a.maps/name,maps[name],32768),i).astype('i8'));self.inv=self.perm.argsort()
                self.save_up_bodies(parts)
                self.uh=hs;self.weights[n]=[mat,torch.empty_like(mat)];return
            u=n.replace('down_proj','up_proj');uw=self.weights[u];ws=[mat,*[torch.empty_like(mat) for _ in range(3)]]
            digest=sha256()
            with self.child_stream(i,cm,u,n,crc) as f:
                for k in range(112):
                    sl=slice(k*128,(k+1)*128);pins=cm['pages'][k];blob=f.read(4*LEAF);digest.update(blob)
                    if sha256(blob).hexdigest()!=pins[1]:raise ValueError('bundle identity')
                    fs=split_bundle(blob,pins[2:])
                    b=open_frame(fs[0],u,128*k,0,1,book,self.uh[k],34*4096,crc)
                    uw[1][sl]=uw[0][sl]+self.up_residual(k,b)
                    packed=b''.join(column_body(p,128,c,k,0) for p in parts);anc=sha256(packed).digest()
                    if anc.hex()!=pins[0]:raise ValueError('wrong down G0 column')
                    y=ws[0][:,sl]
                    col=decode_parent(packed,4096,128,self.dual,column=True) if trellis else decode_column(packed,self.cb,0)
                    if not torch.equal(y,col):raise ValueError('base column order')
                    for j in (1,2,3):
                        b=open_frame(fs[j],n,0,k,j,book,anc,34*4096,crc);anc=sha256(fs[j]).digest()
                        step=decode_column(b,self.cb,j);y=y+step;ws[j][:,sl]=y
                        if k==0 and not np.array_equal(step[:128].cpu().numpy(),decode_body(b[:34*128],128,128,table,j)):
                            raise ValueError('independent down prefix')
                if f.read(1) or digest.hexdigest()!=cm['joint']:raise ValueError('joint file identity')
            raw=bound_bytes(a.side/(n+'.top'),sx[n]['top'],4096);ix,word=unpage(raw,n,BANK,r*c,'top')
            rr=dev(ix.astype('i8')//c);cc=self.inv[dev(ix.astype('i8')%c)];v=dev((word.astype('u4')<<16).view('f4'))
            for w in ws:w[rr,cc]=v
            # Dense reference uses ordinary logical-order GEMMs; source bytes are physically permuted.
            self.weights[u]=[w[self.inv] for w in uw];self.weights[n]=[w[:,self.inv].contiguous() for w in ws]
            self.proof[n]+=cm['joint_bytes']+4096
        def child_stream(self,i,cm,up,down,crc):
            return (a.vbank/f'L{i:02d}.joint').open('rb')
        def save_up_bodies(self,parts):
            pass  # The stock dictionary does not depend on the base indices.
        def up_residual(self,k,body):
            return decode_device(body,128,4096,self.cb,1)
        def allocation(self,arm):
            return 30,2
        def ranks_for_receipt(self,rank):
            return rank.byte()
        def linear(self,n,x,arm):
            w=self.weights[n];i=int(n.split('.')[2]);tr=self.routes[arm]
            width,deep=self.allocation(arm)
            if '.self_attn.' in n:return linear(x,w)
            if n.endswith('gate_proj'):
                y=linear(x,w['diag']);self.g=silu(y);tr[n]='diag';return y
            if n.endswith('up_proj'):
                lo=linear(x,w[0]);energy=(lo*self.g).index_select(-1,self.perm).reshape(*x.shape[:2],112,128).double().square().sum(-1)
                rank=energy.argsort(dim=-1,descending=True,stable=True)[...,:width];self.mask={}
                for k in sorted({deep,width}):
                    phys=torch.zeros_like(energy,dtype=torch.bool).scatter_(-1,rank[...,:k],True)
                    self.mask[k]=phys.repeat_interleave(128,-1).index_select(-1,self.inv)
                y=torch.where(self.mask[width],linear(x,w[1]),lo);tr[n]=[width,width,width,deep]
                for key,t in [('rank',self.ranks_for_receipt(rank)),('x',x[0,16]),('gate',self.g[0,16]),('up',y[0,16])]:
                    self.witness[f'L{i:02d}_{key}']=t.cpu().numpy().copy()
                return y
            y=linear(x,w[0])+linear(x*(self.mask[width]&~self.mask[deep]),w[2]-w[0])+linear(x*self.mask[deep],w[3]-w[0])
            self.witness[f'L{i:02d}_down']=y[0,16].cpu().numpy().copy();tr[n]='paired-v4';return y
    return E


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank'):p.add_argument(k,type=Path)
    p.add_argument('vpin');p.add_argument('phase',choices=('select','dev','gate'));a=p.parse_args();a.pin=CATALOG
    with wsl.gpu_lock(GPU):run(a,engine(a),('v4',),lambda d:d['format']=='B1-T1-ACT-1',
        input_rows=16 if a.phase=='select' else 64,input_pin={'select':SELECT,'dev':INPUT,'gate':GATE_INPUT}[a.phase])
