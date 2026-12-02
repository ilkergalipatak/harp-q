"""Offline fit on the original quantized carrier; emit ordinary equal-size V4 up frames."""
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
from harpq.v4_prefix import BOOK,frame,decode_body
from harpq.v4_unpaid_scale import merge_child,refit
from harpq.w4_activation import CATALOG
from preflight_v4 import original
from qgroup_study import GPU
from score_ffn_floor import run
from score_split_purchase import network
from v4_device import decode_device,encode_device


def fit_rows(phi,old,gold,w):
    d=phi*old[:,None,:];dw=d*w[:,:,None]
    a=d.transpose(1,2)@dw
    diag=a.diagonal(dim1=1,dim2=2)
    rhs=dw.transpose(1,2)@(gold-d.sum(-1)).unsqueeze(2)
    diag.add_(torch.where(diag>0,.1*diag,1.))
    step=torch.linalg.solve(a,rhs).squeeze(2)
    return (old*(1+step.clamp(-.125,.125))).clamp(0,65504).half()


def builder(a,st):
    class Net(network(a,('base',),{'base':(QUOTA,True)},group_width=128)):
        def __init__(self):
            super().__init__();self.by=original(st,a.model);self.crc=native_checksum(a.lib)
            self.layers={};self.stats={};self.extra_receipt['stats']=self.stats
        def save_up_bodies(self,parts):
            self.parents=parts;self.children=[]
        def up_residual(self,k,body):
            if k!=len(self.children):raise ValueError('unordered W4 stripe')
            self.children.append(body);return super().up_residual(k,body)
        def linear(self,n,x,arm):
            out=super().linear(n,x,arm)
            if not n.endswith('up_proj'):return out
            i=int(n.split('.')[2]);tag=f'L{i:02d}';root=bytes.fromhex(BOOK)
            table=self.cb.cpu().numpy();key=n+'.weight';raw=self.by[key].get_tensor(key)
            if raw.shape!=(14336,4096) or raw.dtype!=torch.bfloat16 or len(self.children)!=112:
                raise ValueError('wrong teacher or incomplete parent set')
            xx=x.reshape(2048,64,64).double();g=self.g.reshape(2048,-1)
            power=g[:,self.perm].reshape(2048,112,128).double().square().sum(-1)
            paid=power.argsort(dim=-1,descending=True,stable=True)[:,:20]
            unpaid=torch.ones_like(power,dtype=torch.bool).scatter_(1,paid,False)
            parents=[];leaves=[];changed=0;reencoded=0;errs=torch.zeros(2,dtype=torch.float64,device='cuda')
            cpu_checked=0
            with (a.out/(tag+'.g0')).open('xb') as fb,(a.out/(tag+'.up')).open('xb') as fc:
                for k,(p0,p1) in enumerate(zip(self.parents,self.children,strict=True)):
                    logical=self.perm[128*k:128*(k+1)];sc=np.frombuffer(p0,'<f2',count=8192).reshape(128,64)
                    idx=np.frombuffer(p0,'u1',offset=16384).reshape(128,1024)
                    code=self.cb[torch.from_numpy(idx.copy()).cuda().long()].reshape(128,64,64)
                    os=torch.from_numpy(sc.copy()).cuda().double()
                    if not torch.equal((code*os.float()[:,:,None]).reshape(128,4096),self.weights[n][0][logical]):
                        raise ValueError('baseline W2 order')
                    goal=(xx.reshape(2048,-1)@raw[logical.cpu()].cuda().double().T).T
                    w=g[:,logical].T.double().square()*unpaid[:,k];ss=[]
                    for j in range(0,128,32):
                        sl=slice(j,j+32);phi=torch.einsum('tgc,rgc->rtg',xx,code[sl].double())
                        new=fit_rows(phi,os[sl],goal[sl],w[sl])
                        if k==0 and j==0:
                            ref=refit(phi[7].cpu().numpy(),sc[7],goal[7].cpu().numpy(),w[7].cpu().numpy())
                            if not np.array_equal(new[7].cpu().numpy(),ref):raise ValueError('independent scale regression')
                            cpu_checked+=1
                        ss.append(new)
                    scales=torch.cat(ss);changed+=int((scales!=os).sum())
                    if not torch.isfinite(scales).all():raise ValueError('nonfinite fitted scales')
                    body=scales.cpu().numpy().tobytes()+p0[16384:]
                    newbase=(code*scales.float()[:,:,None]).reshape(128,4096)
                    resid=self.weights[n][1][logical]-newbase
                    oldterm=decode_device(p1,128,4096,self.cb,1);newbody,newterm=encode_device(resid,self.cb,1)
                    def error(term):return (resid-term).reshape(-1,128).double().square().sum(1)
                    olderr,newerr=error(oldterm),error(newterm);take=newerr<olderr
                    reencoded+=int(take.sum());errs+=torch.stack((olderr.sum(),torch.minimum(olderr,newerr).sum()))
                    child=merge_child(p1,newbody,take.cpu().numpy())
                    if k==0:
                        chosen=torch.where(take.reshape(128,32,1),newterm.view(128,32,128),oldterm.view(128,32,128))
                        for z,j,expect in ((body,0,newbase),(child,1,chosen.reshape(128,4096))):
                            if not np.array_equal(decode_body(z,128,4096,table,j),expect.cpu().numpy()):
                                raise ValueError('independent ordinary prefix decode')
                    base=frame(n,k*128,0,0,root,root,body,self.crc);ph=sha256(base).digest()
                    leaf=frame(n,k*128,0,1,root,ph,child,self.crc)
                    if len(base)*112!=self.proof[n] or len(leaf)!=LEAF:raise ValueError('changed frame price')
                    fb.write(base);fc.write(leaf);parents.append(ph.hex());leaves.append(sha256(leaf).hexdigest())
            self.layers[str(i)]=dict(g0=sha256_file(a.out/(tag+'.g0')),child=sha256_file(a.out/(tag+'.up')),
                parents=parents,leaves=leaves,base_bytes=self.proof[n],child_bytes=112*LEAF)
            self.stats[str(i)]=dict(changed=changed,reencoded=reencoded,paid_sse=errs.tolist(),numpy_rows=cpu_checked)
            if i==31:
                save(a.out/'catalog.json',dict(format='HQUSUP01',parent=VBANK,map=MAPS,book=BOOK,inputs=INPUT,
                    shards={n:v[1] for n,v in SHARDS.items()},layers=self.layers))
                self.extra_receipt['catalog']=sha256_file(a.out/'catalog.json')
            return out
    return Net


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','model'):p.add_argument(n,type=Path)
    a=p.parse_args();a.phase='unpaid-bank';a.vpin=VBANK;a.pin=CATALOG
    with wsl.gpu_lock(GPU),ExitStack() as st:
        run(a,builder(a,st),('base',),lambda d:d['format']=='B1-T1-ACT-1',input_pin=INPUT,input_rows=32)
