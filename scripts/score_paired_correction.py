"""Fit on visible histories only; a separate worker applies the sealed paid records."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear,silu
from audit_ffn_floor import read
from harpq import mixtral_wsl as wsl
from harpq.block_codec_fit import INPUT
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.mistral_spec import SHARDS
from harpq.paired_correction import SIZE,fit_factors,frame,optional
from harpq.w4_activation import CATALOG
from preflight_v4 import original
from qgroup_study import GPU,write
from score_ffn_floor import run
from score_split_purchase import network

ARMS=('base','funded','corrected')


def teacher_ffn(by,n,x):
    def apply(which,inp):
        key=n.replace('down_proj',which+'_proj')+'.weight';w=by[key].get_tensor(key)
        shape=(4096,14336) if which=='down' else (14336,4096)
        if w.dtype!=torch.bfloat16 or tuple(w.shape)!=shape:raise ValueError('wrong source FFN')
        return linear(inp,w.cuda().float())
    return apply('down',silu(apply('gate',x))*apply('up',x))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank'):p.add_argument(n,type=Path)
    opt=p.add_mutually_exclusive_group(required=True);opt.add_argument('--model',type=Path);opt.add_argument('--records',type=Path)
    p.add_argument('--pin');p.add_argument('--inspect-model',type=Path);a=p.parse_args();train=a.model is not None
    inspect=a.inspect_model is not None
    if train==bool(a.pin) or train and inspect:raise ValueError('wrong correction mode')
    a.pin,a.cpin=CATALOG,a.pin;a.phase='correction';a.vpin=VBANK
    arms=('funded',) if train else ARMS
    catalog=None if train else read(a.records/'catalog.json',a.cpin)
    if not train and (catalog['format'],catalog['parent'],catalog['inputs'],set(catalog['layers']))!=(
            'HQCOR001',VBANK,INPUT,{str(i) for i in range(32)}):raise ValueError('catalog ancestry')
    quota={k:((20,60,12 if k=='base' else 11,0),True) for k in arms}
    with wsl.gpu_lock(GPU),ExitStack() as st:
        records={}
        class Net(network(a,arms,quota,group_width=128)):
            def __init__(self):
                super().__init__();self.by=original(st,a.model or a.inspect_model) if train or inspect else None
                self.extra_receipt.update(correction='paired-ridge8-v1',catalog=a.cpin,records=records,
                                          original_shards={n:v[1] for n,v in SHARDS.items()} if train or inspect else {})
                if inspect:self.extra_receipt['inspection']='SSE0,SSE1,norm2,dot-v1'
            def linear(self,n,x,k):
                y=super().linear(n,x,k)
                if n.endswith('.gate_proj') and k!='base':self.norm_x=x
                if not n.endswith('.down_proj') or k=='base' or (not train and not inspect and k=='funded'):return y
                i=int(n.split('.')[2]);tag=f'L{i:02d}';z=self.norm_x
                if train:
                    # Fitting never changes the hidden stream that advances to the next layer.
                    xx=z[:,16:].contiguous().reshape(-1,4096)
                    target=teacher_ffn(self.by,n,xx)
                    b,v,stats=fit_factors(xx,target-y[:,16:].reshape(-1,4096),8)
                    raw=frame(i,VBANK,b.half().cpu().numpy(),v.half().cpu().numpy())
                    with (a.out/(tag+'.hqc')).open('xb') as f:f.write(raw)
                    records[str(i)]=dict(sha=sha256(raw).hexdigest(),size=len(raw),**stats)
                    return y
                row=catalog['layers'][str(i)]
                parts=optional(a.records/(tag+'.hqc'),i,VBANK,row['sha'])
                if row['size']!=SIZE:raise ValueError('invalid size in pinned catalog')
                if parts is None:
                    records[str(i)]=dict(sha=row['sha'],size=0)
                    return y
                b,v=[torch.from_numpy(t.copy()).cuda().float() for t in parts]
                c=(z@b)@v.T;out=y+c
                if inspect:
                    g=teacher_ffn(self.by,n,z[:,16:].contiguous().reshape(-1,4096)).reshape(64,48,4096).double()
                    e=g-y[:,16:].double();f=g-out[:,16:].double();delta=out[:,16:].double()-y[:,16:].double()
                    self.witness[tag+'_'+k+'_geometry']=torch.stack([t.sum((1,2)) for t in
                           (e.square(),f.square(),delta.square(),delta*e)],1).cpu().numpy()
                    if k=='funded':return y
                for name,t in [('cx',z),('cy',y),('co',out)]:
                    self.witness[tag+'_'+name]=t[0,16].cpu().numpy().copy()
                records[str(i)]=dict(sha=row['sha'],size=SIZE)
                return out
        run(a,Net,arms,lambda d:d['format']=='B1-T1-ACT-1',input_pin=INPUT if train else CAL_INPUT,input_rows=32 if train else 64)
        if train:write(a.out/'catalog.json',dict(format='HQCOR001',parent=VBANK,inputs=INPUT,layers=records))
