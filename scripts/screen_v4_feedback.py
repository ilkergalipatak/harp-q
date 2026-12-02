"""Encode real up stripes on the unchanged fit carrier; no held labels or language claims."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from harpq import mixtral_wsl as wsl
from harpq.block_codec_fit import INPUT
from harpq.channel_bands import LEAF
from harpq.conditional_up import VBANK
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from harpq.refinement_regret import QUOTA
from harpq.v4_prefix import BOOK,decode_body,frame,open_frame
from harpq.v4_unpaid_scale import BANDS
from harpq.w4_activation import CATALOG
from preflight_v4 import original
from qgroup_study import GPU
from score_ffn_floor import run
from score_split_purchase import network
from v4_feedback_device import Encoder,TileEncoder

OTHER=(7,23,39,55,71,87,103,110)


def geometry(x):
    h=x.T@x/len(x);ridge=.1*h.diagonal().mean().clone();h.diagonal().add_(ridge)
    return h,ridge


def regression(e,n,x,*,bands_used=BANDS,tiled=False,reverse=False):
    root=bytes.fromhex(BOOK);key=n+'.weight';raw=e.by[key].get_tensor(key)
    if raw.dtype!=torch.bfloat16 or raw.shape!=(14336,4096):raise ValueError('wrong source shape')
    bands=torch.tensor(bands_used,device='cuda');logical=e.perm.view(112,128)[bands].flatten()
    w=raw[logical.cpu()].cuda().double();xx=x.reshape(2048,4096).double();train=xx[1024:] if reverse else xx[:1024]
    h,ridge=geometry(train);enc=(TileEncoder if tiled else Encoder)(h,e.cb);table=e.cb.cpu().numpy()
    g=e.g.reshape(2048,14336);power=g[:,e.perm].view(2048,112,128).double().square().sum(2)
    top=power.argsort(dim=1,descending=True,stable=True)[:,:20]
    paid=(top[:,:,None]==bands).any(1).repeat_interleave(128,1);gate=g[:,logical].double().square()
    weights=[gate*(~paid),gate*paid];stock=[z[logical].double() for z in e.weights[n]]
    def elemerr(diff,j):
        return ((xx@diff.T).square()*weights[j]).reshape(32,-1).sum(1)
    sums=[[elemerr(w-stock[j],j)] for j in range(2)];sc=[];prices=[];drift=[];ids_changed=[];checks=[]
    for j,parts in enumerate((e.parents,e.children)):
        fields=8192 if not j else 4096
        sc.append(torch.from_numpy(np.stack([np.frombuffer(parts[k],'<f2',count=fields).reshape(128,-1)
            for k in bands_used])).cuda().reshape(1024,-1).repeat_interleave(16 if not j else 32,1))
    # Independent direct-Schur witness using a small principal subproblem from actual rows/activations.
    small=Encoder(h[-12:,-12:],e.cb);sw=w[:3,-12:];ss=sc[0][:3,-3:]
    probe=dict(h=h[-12:,-12:].cpu().tolist(),w=sw.cpu().tolist(),s=ss.cpu().tolist(),
               codes=[small.encode(sw,ss,m)[0].cpu().tolist() for m in (False,True)])
    for feedback in (False,True):
        acc=torch.zeros_like(w);parents=[root]*8;changed=[];bill=[0,0]
        for j,parts in enumerate((e.parents,e.children)):
            target=w-acc;ids,term,pred=enc.encode(target,sc[j],feedback)
            if feedback:
                diff=target-term
                if tiled:
                    actual=sum((train[:,k:k+128]@diff[:,k:k+128].T).square().mean(0) for k in range(0,4096,128))
                else:actual=(train@diff.T).square().mean(0)
                actual+=ridge*diff.square().sum(1)
                rel=((actual-pred).abs()/actual.clamp_min(1e-30)).max().item();checks.append(rel)
                if not rel<1e-8:raise ValueError('innovation does not equal damped full-metric error')
            acc=(acc.float()+term.float()).double();sums[j].append(elemerr(w-acc,j))
            if j:drift.append(elemerr(stock[1]-acc,j).cpu().tolist())
            fields=8192 if not j else 4096;delta=0
            for bi,k in enumerate(bands_used):
                sl=slice(bi*128,bi*128+128);code=ids[sl].cpu().numpy()
                body=parts[k][:2*fields]+code.tobytes();delta+=int((code.ravel()!=np.frombuffer(parts[k],'u1',offset=2*fields)).sum())
                rawframe=frame(n,128*k,0,j,root,parents[bi],body,e.crc)
                if len(rawframe)!=(LEAF if j else e.proof[n]//112):raise ValueError('changed price')
                decoded=open_frame(rawframe,n,128*k,0,j,root,parents[bi],len(body),e.crc)
                if not np.array_equal(decode_body(decoded,128,4096,table,j),term[sl].cpu().numpy()):raise ValueError('CPU prefix term')
                parents[bi]=sha256(rawframe).digest();bill[j]+=len(rawframe)
            changed.append(delta)
        prices.append(bill);ids_changed.append(changed)
    return dict(energy=torch.stack([torch.stack(v,1) for v in sums],1).cpu().tolist(),paid_drift=drift,
                changed=ids_changed,price=prices,identity=checks,probe=probe)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','model'):p.add_argument(n,type=Path)
    p.add_argument('--tiles',action='store_true');a=p.parse_args();a.vpin=VBANK;a.pin=CATALOG
    a.phase='feedback-tile-fit' if a.tiles else 'feedback-fit';bands_used=OTHER if a.tiles else BANDS
    with wsl.gpu_lock(GPU),ExitStack() as st:
        class Net(network(a,('base',),{'base':(QUOTA,True)},group_width=128)):
            def __init__(self):
                super().__init__();self.by=original(st,a.model);self.crc=native_checksum(a.lib);self.rows={}
                self.extra_receipt.update(details=self.rows,bf16_shards={n:v[1] for n,v in SHARDS.items()})
            def save_up_bodies(self,parts):self.parents={k:parts[k] for k in bands_used};self.children={}
            def up_residual(self,k,body):
                if k in bands_used:self.children[k]=body
                return super().up_residual(k,body)
            def linear(self,n,x,k):
                y=super().linear(n,x,k)
                if n.endswith('up_proj'):
                    i=n.split('.')[2]
                    if a.tiles:
                        self.rows[i]={k:regression(self,n,x,bands_used=OTHER,tiled=k!='dense',reverse=k=='reverse')
                                      for k in ('dense','forward','reverse')}
                        self.extra_receipt['tile_stripes']=list(OTHER)
                    else:self.rows[i]=regression(self,n,x)
                return y
        run(a,Net,('base',),lambda d:d['format']=='B1-T1-ACT-1',input_pin=INPUT,input_rows=32)
