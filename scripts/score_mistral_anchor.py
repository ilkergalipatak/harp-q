"""GPU 0 quality oracle: authenticate disk packets, transfer packed bits, expand one matrix on device."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open
from transformers import MistralForCausalLM
from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding

from harpq import mixtral_wsl as wsl
from harpq.anchor_packets import decode_stripe,read_matrix,paired_gate
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.mistral_quality import token_losses
from harpq.mistral_spec import SHARDS,names
from harpq.oracle_linear import OracleLinear
from replay_mistral_original_wsl import ARCHIVE,original_config
from screen_mistral_gram import GPU,PANEL,check


class PacketLinear:
    def __init__(self,root,index,crc):
        self.root,self.index,self.crc=root,index,crc
        self.buffer=torch.empty(max(int(np.prod(m['shape'])) for m in index.values()),device='cuda')
        self.shifts=torch.tensor([0,2,4,6],device='cuda',dtype=torch.uint8)

    def expand(self,parts,cols):
        def digits(v):
            return ((v[:,None]>>self.shifts)&3).reshape(-1,128)
        parts=[torch.from_numpy(np.frombuffer(b,'u1').copy()).cuda() for b in parts]
        hi=digits(parts[0][2*cols:])
        s=parts[0][:2*cols].view(torch.float16).float()[:,None]
        sign=torch.where(hi>=2,-1.,1.)
        val=((hi&1)*4).float()
        val+=1 if len(parts)==1 else digits(parts[1])
        for i,d in enumerate(parts[2:]):
            z=digits(d).to(torch.int8)
            val+=torch.where(z>=2,z-4,z).float()/(4 if i==0 else 16)
        return (sign*val*s).reshape(128,cols)

    def linear(self,name,x,arm):
        depth=(3 if '.self_attn.' in name else 2) if arm=='mixed' else int(arm)
        m=self.index[name]; rows,cols=m['shape']
        w=self.buffer[:rows*cols].view(rows,cols)
        for row,bodies,file_bytes in read_matrix(self.root,name,m,depth,self.crc):
            check(len(bodies)==depth,'unplanned fallback in quality run')
            stripe=self.expand(bodies,cols)
            if not row:  # CPU numerical witness independently decodes this stripe for each matrix/arm.
                check(np.array_equal(stripe.cpu().numpy(),decode_stripe(bodies,cols)),'stripe oracle')
                self.proof_d2h+=stripe.numel()*4
            self.payload+=sum(map(len,bodies)); self.read+=file_bytes
            w[row:row+128].copy_(stripe)
        if arm=='2':
            cpu=w.cpu().numpy();self.proof_d2h+=w.numel()*4
            cpu[cpu==0]=0
            check(sha256(cpu).hexdigest()==m['static_rtn_float32'],'GPU differs from independent static RTN')
        return torch.nn.functional.linear(x,w)


def anchor_skeleton(index,engine):
    cfg=original_config()
    proj,shared=names(True)
    with torch.device('meta'): net=MistralForCausalLM(cfg)
    state=SimpleNamespace(one_matrix=engine,names=[],prefix=None)
    order=[n for n,_ in net.named_modules() if n in proj];check(len(order)==224,'inventory')
    for n in order:
        parent,k=n.rsplit('.',1)
        check(list(net.get_submodule(n).weight.shape)==index[n]['shape'],'model geometry')
        setattr(net.get_submodule(parent),k,OracleLinear(n,state))
    return net,state,order,shared,cfg


def attach_model(model,index,engine):
    net,state,order,shared,cfg=anchor_skeleton(index,engine)
    shared_bytes=0; shared_device_bytes=0;loaded=set()
    for fname,(size,h) in SHARDS.items():
        p=model/fname
        check(p.stat().st_size==size and sha256_file(p)==h,'original checkpoint hash')
        with safe_open(p,framework='pt',device='cpu') as shard:
            for n in shared.intersection(shard.keys()):
                check(n not in loaded,'duplicate shared');loaded.add(n)
                t=shard.get_tensor(n);parent,k=n.rsplit('.',1)
                shared_bytes+=t.numel()*t.element_size();shared_device_bytes+=t.numel()*4
                setattr(net.get_submodule(parent),k,torch.nn.Parameter(t.float().cuda(),requires_grad=False))
    check(loaded==shared,'missing shared weights')
    net.model.rotary_emb=MistralRotaryEmbedding(cfg,device='cuda');net.eval()
    return net,state,order,shared_bytes,shared_device_bytes


@torch.inference_mode()
def score(a):
    idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    meta=json.loads(bound_bytes(a.packs/'manifest.json',a.manifest_sha,1<<20))
    proj,_=names(True);index=meta['matrices']
    check(meta['format']=='HQRA0001' and set(index)==proj and meta['shards']=={k:list(v) for k,v in SHARDS.items()},'manifest')
    ids=np.load(BytesIO(bound_bytes(a.panel,PANEL[0],65536)),allow_pickle=False)
    check(ids.shape==(64,65) and ids.dtype==np.int64,'panel')
    archive=json.loads(bound_bytes(a.archive,ARCHIVE,1<<20))
    engine=PacketLinear(a.packs,index,native_checksum(a.library))
    net,state,order,shared_bytes,shared_device_bytes=attach_model(a.model,index,engine)
    x=torch.from_numpy(ids[:,:-1].copy()).cuda()
    a.out.mkdir(mode=0o700)
    for arm in ('2','1','3','4','mixed'):
        state.prefix=arm;state.names.clear();engine.payload=engine.read=engine.proof_d2h=0
        y=net(input_ids=x,use_cache=False)
        check(state.names==order and y.logits.shape==(64,64,32000) and y.past_key_values is None,'graph')
        losses=token_losses(y.logits.cpu().numpy(),ids[:,1:]).mean(1);del y
        exp=sum(sum(index[n]['size'][:((3 if '.self_attn.' in n else 2) if arm=='mixed' else int(arm))]) for n in order)
        check(engine.read==exp and engine.read>engine.payload,'packet accounting')
        result=dict(arm=arm,panel=PANEL[0],archive=ARCHIVE,manifest=a.manifest_sha,gpu=GPU,idle=idle,
                    windows=losses.tolist(),nll=float(losses.mean()),ppl=float(np.exp(losses.mean())),
                    vs_q4_k_m=paired_gate(losses,archive['arms']['q4_k_m']['windows']),
                    calls=len(order),file_read=engine.read,packed_h2d=engine.payload,proof_d2h=engine.proof_d2h,
                    static_rtn_full_matrix_hashes=len(order) if arm=='2' else 0,shared_checkpoint=shared_bytes,
                    shared_device=shared_device_bytes,workspace_dense=engine.buffer.numel()*4)
        with (a.out/f'{arm}.json').open('x') as f: json.dump(result,f,sort_keys=True,allow_nan=False)
        print('completed',arm,result['nll'],result['vs_q4_k_m'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','packs','library','panel','archive','out'): p.add_argument(k,type=Path)
    p.add_argument('manifest_sha')
    with wsl.gpu_lock(GPU): score(p.parse_args())
