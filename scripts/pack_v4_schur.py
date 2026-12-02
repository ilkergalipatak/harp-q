"""Offline disjoint row confirmation or complete equal-price V4 up-bank conversion."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from budget_scope import save
from harpq import mixtral_wsl as wsl
from harpq.block_codec_fit import INPUT
from harpq.channel_bands import LEAF
from harpq.conditional_up import VBANK
from harpq.integrity import sha256_file
from harpq.learned_bands import MAPS
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from harpq.refinement_regret import QUOTA
from harpq.v4_feedback import remaining_stripes
from harpq.v4_prefix import BOOK,frame,decode_body
from harpq.w4_activation import CATALOG
from preflight_v4 import original
from qgroup_study import GPU
from score_ffn_floor import run
from score_split_purchase import network


class Dictionary:
    def __init__(self,x,cb):
        t=x.reshape(len(x),32,128).transpose(0,1)
        self.h=t.transpose(1,2)@t/len(x);diag=self.h.diagonal(dim1=1,dim2=2)
        diag.add_(.1*diag.mean().clone());self.cb=cb.double()
        u=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(self.h)),upper=True)
        blocks=u.reshape(32,32,4,32,4).diagonal(dim1=1,dim2=3).permute(0,3,1,2).reshape(1024,4,4)
        self.inv=torch.linalg.inv(blocks);self.words=self.cb@self.inv;self.norm=self.words.square().sum(-1)

    def encode(self,w,raw,j):
        g=128 if j else 64;n=128*4096//g
        sc=np.frombuffer(raw,'<f2',count=n).reshape(128,-1)
        s=torch.from_numpy(sc.copy()).cuda().double().repeat_interleave(g//4,1).T
        vec=w.reshape(128,1024,4).transpose(0,1);codes=[]
        for lo in range(0,1024,64):
            sl=slice(lo,lo+64);v=(vec[sl]@self.inv[sl])@self.words[sl].transpose(1,2)
            v.mul_(2).sub_(s[sl,:,None]*self.norm[sl,None,:]);ids=v.argmax(-1)
            codes.append(torch.where(s[sl]>0,ids,0).byte())
        idx=torch.cat(codes).T.contiguous();term=(self.cb[idx.long()]*s.T[:,:,None]).reshape(128,4096)
        return raw[:2*n]+idx.cpu().numpy().tobytes(),term,idx,s.T


def convert(e,n,x,a,bank):
    key=n+'.weight';raw=e.by[key].get_tensor(key);i=int(n.split('.')[2]);tag=f'L{i:02d}';root=bytes.fromhex(BOOK)
    if raw.dtype!=torch.bfloat16 or raw.shape!=(14336,4096):raise ValueError('wrong teacher')
    xx=x.reshape(2048,4096).double();encs=[Dictionary(v,e.cb) for v in ((xx,) if bank else (xx[:1024],xx[1024:]))]
    stripes=range(112) if bank else remaining_stripes();g=e.g.reshape(2048,14336)
    ranks=g[:,e.perm].reshape(2048,112,128).double().square().sum(2).argsort(dim=1,descending=True,stable=True)
    paid=torch.zeros_like(ranks,dtype=torch.bool).scatter_(1,ranks[:,:20],True)
    energy=torch.zeros(len(encs),32,2,2,dtype=torch.float64,device='cuda')
    bills=np.zeros((len(encs),2),dtype='i8');changed=bills.copy();proof=[];parents=[];leaves=[]
    with ExitStack() as files:
        if bank:
            out=[files.enter_context((a.out/(tag+s)).open('xb')) for s in ('.g0','.up')]
        for k in stripes:
            logical=e.perm[k*128:(k+1)*128];gold=raw[logical.cpu()].cuda().double();gg=g[:,logical].double().square()
            if not bank:
                weights=(gg*(~paid[:,k,None]),gg*paid[:,k,None])
                def err(diff,j):return ((xx@diff.T).square()*weights[j]).reshape(32,64*128).sum(1)
                for j in range(2):energy[:,:,j,0]+=err(gold-e.weights[n][j][logical].double(),j)
            for fold,enc in enumerate(encs):
                acc=torch.zeros_like(gold);parent=root
                for j,source in enumerate((e.parents[k],e.children[k])):
                    target=gold-acc;body,term,idx,s=enc.encode(target,source,j)
                    acc=(acc.float()+term.float()).double()
                    rec=frame(n,k*128,0,j,root,parent,body,e.crc);parent=sha256(rec).digest()
                    if len(rec)!=(LEAF if j else e.proof[n]//112):raise ValueError('frame price drift')
                    bills[fold,j]+=len(rec)
                    changed[fold,j]+=np.count_nonzero(np.frombuffer(body,'u1')[-128*1024:]!=np.frombuffer(source,'u1')[-128*1024:])
                    if k==stripes[0]:
                        if not np.array_equal(decode_body(body,128,4096,e.table,j),term.cpu().numpy()):
                            raise ValueError('independent existing decoder mismatch')
                        tile=(17*i+5)%32;pos=128*tile+116;sl=slice(pos,pos+12);cs=slice(pos//4,pos//4+3)
                        proof.append(dict(h=enc.h[tile,-12:,-12:].cpu().tolist(),w=target[:2,sl].cpu().tolist(),
                                          s=s[:2,cs].cpu().tolist(),codes=idx[:2,cs].cpu().tolist()))
                    if bank:
                        out[j].write(rec);(leaves if j else parents).append(parent.hex())
                    else:energy[fold,:,j,1]+=err(gold-acc,j)
    if bank:
        e.catalog[str(i)]=dict(g0=sha256_file(a.out/(tag+'.g0')),child=sha256_file(a.out/(tag+'.up')),
                              base_bytes=int(bills[0,0]),child_bytes=int(bills[0,1]),parents=parents,leaves=leaves)
    return dict(price=bills.tolist(),changed=changed.tolist(),probe=proof,energy=None if bank else energy.cpu().tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','model'):p.add_argument(n,type=Path)
    p.add_argument('--bank',dest='build_bank',action='store_true');a=p.parse_args();a.vpin=VBANK;a.pin=CATALOG
    a.phase='schur-bank' if a.build_bank else 'schur-verify'
    with wsl.gpu_lock(GPU),ExitStack() as st:
        class Net(network(a,('base',),{'base':(QUOTA,True)},group_width=128)):
            def __init__(self):
                super().__init__();self.by=original(st,a.model);self.crc=native_checksum(a.lib);self.table=self.cb.cpu().numpy()
                self.details={};self.catalog={};self.extra_receipt.update(details=self.details,
                    rule=a.phase,bf16_shards={n:v[1] for n,v in SHARDS.items()})
            def save_up_bodies(self,parts):self.parents=parts;self.children={}
            def up_residual(self,k,body):
                self.children[k]=body;return super().up_residual(k,body)
            def linear(self,n,x,k):
                out=super().linear(n,x,k)
                if n.endswith('up_proj'):
                    i=n.split('.')[2];self.details[i]=convert(self,n,x,a,a.build_bank)
                    if a.build_bank and i=='31':
                        save(a.out/'catalog.json',dict(format='HQSCUP01',parent=VBANK,map=MAPS,book=BOOK,inputs=INPUT,
                                                       shards={n:v[1] for n,v in SHARDS.items()},layers=self.catalog))
                        self.extra_receipt['catalog']=sha256_file(a.out/'catalog.json')
                return out
        run(a,Net,('base',),lambda d:d['format']=='B1-T1-ACT-1',input_pin=INPUT,input_rows=32)
