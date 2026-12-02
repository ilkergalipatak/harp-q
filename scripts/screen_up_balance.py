"""Label-free balanced up G0/G1 mechanism screen; never changes the stock carrier."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from harpq import mixtral_wsl as wsl
from harpq.block_codec_fit import INPUT
from harpq.conditional_up import VBANK
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from harpq.refinement_regret import QUOTA
from harpq.up_balance import STRIPES,fit,pack,unpack
from harpq.v4_prefix import BOOK,frame,open_frame,decode_body
from harpq.w4_activation import CATALOG
from preflight_v4 import original
from qgroup_study import GPU
from score_ffn_floor import run
from score_split_purchase import network
from v4_device import encode_device

DESC=sha256(b'HARPQ-private:up-only-2exp-v1:'+bytes.fromhex(BOOK)).digest()


def screen(e,n,x):
    i=int(n.split('.')[2]);xx=x.reshape(2048,4096).double()
    rms=xx[:1024].square().mean(0).sqrt().cpu().numpy();exp=fit(rms);blob=pack(exp)
    scale=torch.from_numpy(np.exp2(unpack(blob).astype('f4'))).cuda()
    raw=e.by[n+'.weight'].get_tensor(n+'.weight')
    if raw.shape!=(14336,4096) or raw.dtype!=torch.bfloat16:raise ValueError('wrong source')
    g=e.g.reshape(2048,14336)
    rank=g[:,e.perm].double().reshape(2048,112,128).square().sum(-1).argsort(dim=1,descending=True,stable=True)
    paid=torch.zeros_like(rank,dtype=torch.bool).scatter_(1,rank[:,:20],True)
    energy=torch.zeros((2,32,2,2),device='cuda',dtype=torch.float64);digest=sha256()
    for group,stripes in enumerate(STRIPES):
        for k in stripes:
            rows=e.perm[128*k:128*k+128];w=raw[rows.cpu()].cuda().float();target=w*scale
            # Direct reference: identical physical dot products after compensation.
            test=x.reshape(2048,4096)[::61]
            if not torch.equal(test@w.T,(test/scale)@target.T):raise ValueError('changed unquantized dot')
            gate=g[:,rows].double().square();anc=DESC;prev=torch.zeros_like(w);prev_id=torch.zeros_like(w)
            for j,old in enumerate((e.parents[k],e.children[k])):
                body_id,unit=encode_device(w-prev_id,e.cb,j);prev_id+=unit
                if body_id!=old or not torch.equal(prev_id,e.weights[n][j][rows]):raise ValueError('identity is not stock')
                body,unit=encode_device(target-prev,e.cb,j);prev+=unit
                payload=body if j else blob+body
                f=frame('balance.'+n,128*k,0,j,DESC,anc,payload,e.crc)
                if len(f)!=(35 if j else 37)*4096:raise ValueError('oversized parent or child')
                obs=open_frame(f,'balance.'+n,128*k,0,j,DESC,anc,len(payload),e.crc)
                if j==0 and not np.array_equal(unpack(obs[:1536]),exp):raise ValueError('embedded scales')
                cpu=decode_body(obs if j else obs[1536:],128,4096,e.table,j)
                if not np.array_equal(cpu,unit.cpu().numpy()):raise ValueError('independent decoded term')
                anc=sha256(f).digest();digest.update(anc)
                mask=gate*(paid[:,k,None] if j else ~paid[:,k,None])
                for arm,approx in enumerate((prev_id,prev/scale)):
                    weighted=(xx@(w-approx).double().T).square()*mask
                    energy[group,:,j,arm]+=weighted.reshape(32,-1).sum(1)
    return dict(energy=energy.cpu().tolist(),counts=np.bincount(exp.astype(int)+2,minlength=5).tolist(),
                map_sha=sha256(blob).hexdigest(),frames_sha=digest.hexdigest(),stripes=STRIPES)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','model'):p.add_argument(n,type=Path)
    a=p.parse_args();a.vpin=VBANK;a.pin=CATALOG;a.phase='balance-fit'
    with wsl.gpu_lock(GPU),ExitStack() as st:
        class Net(network(a,('base',),{'base':(QUOTA,True)},group_width=128)):
            def __init__(self):
                super().__init__();self.by=original(st,a.model);self.crc=native_checksum(a.lib);self.table=self.cb.cpu().numpy()
                self.details={};self.extra_receipt.update(details=self.details,rule=a.phase,
                    bf16_shards={n:v[1] for n,v in SHARDS.items()})
            def save_up_bodies(self,parts):self.parents=parts;self.children={}
            def up_residual(self,k,body):
                self.children[k]=body;return super().up_residual(k,body)
            def linear(self,n,x,k):
                y=super().linear(n,x,k)
                if n.endswith('up_proj'):self.details[n.split('.')[2]]=screen(self,n,x)
                return y
        run(a,Net,('base',),lambda d:d['format']=='B1-T1-ACT-1',input_pin=INPUT,input_rows=32)
