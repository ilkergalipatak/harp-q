"""Blind language oracle for learned routes and actually refitted progressive packets."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear,silu
from audit_rank_budget import read
from budget_scope import save
from harpq import mixtral_wsl as wsl
from harpq.channel_bands import LEAF,band_part,open_band,split_bundle
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import GATE_INPUT,MAPS,SEED,decode_map
from harpq.w2_first import decode,length,size,unwrap
from harpq.w2_sparse import unpage
from harpq.w4_activation import CATALOG
from native_w2_first import BANK,SIDE
from qgroup_study import GPU
from score_ffn_floor import INPUT,run
from score_w4_tiers import family
from score_w2_first import expand

ARMS=('old8','old-full','random8','freq8','coact8','new-old8','new8','new0','new-full')
DIAG=('new8','new-uphi','new-downhi','new-full')


def dev(x):return torch.from_numpy(np.array(x,copy=True)).cuda()


def bases(raw,n,c,pin,crc):
    u=size(c,'g0')
    if sha256(raw).hexdigest()!=pin or len(raw)%u:raise ValueError('wrong refit base')
    parts=[];roots=[]
    for row in range(len(raw)//u):
        f=raw[row*u:(row+1)*u];parts.append(unwrap(f,n,128*row,c,'g0',bytes(32),crc));roots.append(sha256(f).digest())
    return parts,roots


def decode_joint(blob,idx,n,upbase,uphash,downbase,pins,crc):
    if sha256(blob).hexdigest()!=pins[1]:raise ValueError('wrong selected joint frame')
    frames=split_bundle(blob,pins[2:]);root=sha256(b''.join(downbase)).digest()
    if root.hex()!=pins[0]:raise ValueError('wrong selected G0 column')
    up=unwrap(frames[0],n.replace('down_proj','up_proj'),128*idx,4096,'t1',uphash,crc)
    down=[b''.join(downbase)]
    for k in range(1,4):
        z=open_band(frames[k],n,idx,k,root,32*length(128,'t'+str(k)),crc);down.append(z);root=sha256(frames[k]).digest()
    return up,down


def down_endpoints(blobs,shifts,*,middle=False):
    # Each physical band contains 32 independently encoded 128×128 tiles.
    q=[dev(np.frombuffer(z,'u1').reshape(32,-1)) for z in blobs]
    def scale(z,start):return z[:,start:start+256].contiguous().view(torch.float16).float().unsqueeze(-1)
    def idx(z):return ((z[:,-4096:,None]>>shifts)&3).reshape(32,128,128)
    a,b=scale(q[0],0),scale(q[0],256);g=idx(q[0]);hi=(g&1)!=0;sg=torch.where(g>=2,-1.,1.)
    y0=sg*torch.where(hi,b,a);t=(a+b)*.5;z=q[1];tab=z[:,:32].contiguous().view(torch.float32).reshape(32,2,4)
    j=idx(z).long();rows=torch.arange(32,device=z.device).view(32,1,1)
    y=sg*torch.where(hi,t+(scale(z,32)-t).clamp_min(0)*tab[rows,1,j],t*tab[rows,0,j])
    mids=[]
    for z in q[2:]:
        if middle:mids.append(y.reshape(4096,128).clone())
        y+=scale(z,0)*(idx(z).float()-1)
    if middle:return y0.reshape(4096,128),*mids,y.reshape(4096,128)
    return y0.reshape(4096,128),y.reshape(4096,128)


def engine(a):
    maps=read(a.maps/'manifest.json',MAPS)['maps'];cat=read(a.refit/'catalog.json',a.refit_pin,2<<20)
    if (cat['maps'],cat['source'],cat['up'])!=(MAPS,BANK,CATALOG):raise ValueError('refit ancestry')
    sx=read(a.side/'manifest.json',SIDE)['matrices']
    class E(family(a.bank,a.side,a.fit.parent,include_down_base=True)):
        def __init__(self):
            super().__init__();self.routes={k:{} for k in (DIAG if a.isolate else ARMS)};self.extra_receipt=dict(refit=a.refit_pin,maps=MAPS,physical_bytes={})
        def load(self,n,m,root,crc,fit):
            super().load(n,m,root,crc,fit)
            if not n.endswith('down_proj'):return
            i=int(n.split('.')[2]);cm=cat['layers'][str(i)];up=n.replace('down_proj','up_proj')
            self.orders={k:dev(decode_map(bound_bytes(a.maps/f'L{i:02d}.{k}',maps[f'L{i:02d}.{k}'],32768),i).astype('i8')) for k in ('freq','coact')}
            self.orders['random']=dev(np.random.default_rng(SEED+i).permutation(14336));self.orders['old']=torch.arange(14336,device='cuda')
            perm=self.orders['coact'];ub,uh=bases((a.refit/(up+'.g0')).read_bytes(),up,4096,cm['up'],crc)
            db,_=bases((a.refit/(n+'.g0')).read_bytes(),n,14336,cm['down'],crc)
            uw,dw=self.weights[up],self.weights[n]
            for w in (uw,dw):
                for k in ('lo','hi'):w[k]=torch.empty_like(w['g2'])
            extended=getattr(a,'ladder',False)
            if extended:
                for k in ('mid4','mid6'):dw[k]=torch.empty_like(dw['g2'])
            with (a.refit/f'L{i:02d}.joint').open('rb') as f:
                for j in range(112):
                    ds=[band_part(p,'g0',14336,j) for p in db];blob=f.read(4*LEAF);ch,tiles=decode_joint(blob,j,n,ub[j],uh[j],ds,cm['pages'][j],crc)
                    idx=perm[128*j:128*j+128]
                    p=[dev(np.frombuffer(z,'u1')) for z in (ub[j],ch)]
                    uw['lo'][idx]=expand(p[:1],'t',4096,self.shifts);uw['hi'][idx]=expand(p,'t',4096,self.shifts)
                    endpoints=down_endpoints(tiles,self.shifts,middle=extended)
                    low,high=endpoints[0],endpoints[-1]
                    if extended:dw['mid4'][:,idx],dw['mid6'][:,idx]=endpoints[1:3]
                    if j==0:
                        words=[z[:length(128,t)] for z,t in zip(tiles,('g0','t1','t2','t3'),strict=True)]
                        if not np.array_equal(high[:128].cpu().numpy(),decode(words,'t',128)):raise ValueError('refit independent tile')
                        if extended and any(not np.array_equal(t[:128].cpu().numpy(),decode(words[:j],'t',128))
                                            for j,t in enumerate(endpoints,1)):raise ValueError('intermediate prefix parity')
                    dw['lo'][:,idx]=low;dw['hi'][:,idx]=high
                if f.read(1):raise ValueError('trailing joint bytes')
            if not torch.equal(uw['lo'],uw['g2']) or not torch.equal(uw['hi'],uw['diag']):raise ValueError('up changed')
            ex,words=unpage(bound_bytes(a.side/(n+'.top'),sx[n]['top'],4096),n,BANK,4096*14336,'top')
            for k in (('lo','mid4','mid6','hi') if extended else ('lo','hi')):
                dw[k].view(-1)[dev(ex.astype('i8'))]=dev((words.astype('u4')<<16).view('f4'))
            self.extra_receipt['physical_bytes'][str(i)]=112*(4*LEAF+size(4096,'g0'))+32*size(14336,'g0')+4096
        def linear(self,n,x,arm):
            w=self.weights[n]
            if 'attn' in w:return linear(x,w['attn'])
            i=int(n.split('.')[2]);v=arm.startswith('new');key=f'L{i:02d}_'
            if n.endswith('gate_proj'):
                y=linear(x,w['diag']);self.gate=silu(y);self.routes[arm][n]='diag';return y
            if n.endswith('up_proj'):
                hi=w['hi' if v else 'diag'];lo=w['lo' if v else 'g2']
                if arm.endswith('full'):self.routes[arm][n]='full';return linear(x,hi)
                cheap=linear(x,lo)
                if arm=='new0':self.routes[arm][n]='base';return cheap
                order=self.orders[{'new8':'coact','new-old8':'old','new-uphi':'coact','new-downhi':'coact'}.get(arm,arm[:-1])]
                energy=(cheap*self.gate).index_select(-1,order).reshape(64,64,112,128).double().square().sum(-1)
                ids=energy.argsort(dim=-1,descending=True,stable=True)[:,:,:8];selected=torch.zeros_like(energy,dtype=torch.bool).scatter_(-1,ids,True)
                self.mask=torch.empty_like(cheap,dtype=torch.bool);self.mask[:,:,order]=selected.repeat_interleave(128,-1)
                self.routes[arm][n]=[8,float(energy.masked_fill(~selected,0).sum()/energy.sum())]
                y=linear(x,hi) if arm=='new-uphi' else torch.where(self.mask,linear(x,hi),cheap)
                if arm=='new8':
                    self.witness[key+'routes']=ids.sort(-1).values.byte().cpu().numpy()
                    for name,t in [('x',x),('gate',self.gate),('up',y)]:self.witness[key+name]=t[0,16].cpu().numpy().copy()
                return y
            self.routes[arm][n]='paired-'+arm;lo=w['lo' if v else 'g2'];hi=w['hi' if v else 't8']
            if arm.endswith('full') or arm=='new-downhi':return linear(x,hi)
            y=linear(x,lo)
            if arm!='new0':y+=linear(x*self.mask,hi-lo)
            if arm=='new8':
                for name,t in [('dx',x),('down',y)]:self.witness[key+name]=t[0,16].cpu().numpy().copy()
            return y
    return E


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','refit'):p.add_argument(n,type=Path)
    p.add_argument('refit_pin');p.add_argument('--gate',action='store_true');p.add_argument('--isolate',action='store_true')
    a=p.parse_args();a.pin=CATALOG
    with wsl.gpu_lock(GPU):run(a,engine(a),DIAG if a.isolate else ARMS,lambda d:d['format']=='B1-T1-ACT-1',input_pin=GATE_INPUT if a.gate else INPUT)
