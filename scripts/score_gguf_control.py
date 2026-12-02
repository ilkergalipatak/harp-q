"""Untimed, layer-streamed GGUF reference on the HARP-Q eager FP32 Mistral graph."""
import argparse
from collections import Counter
import ctypes as ct
from hashlib import sha256
from pathlib import Path

import gguf
from gguf.quants import Q4_K, Q6_K
import numpy as np
import torch
from torch.nn.functional import linear

from budget_scope import cgroup, save
from harpq import mixtral_wsl as wsl
from harpq.conditional_up import CAL_INPUT
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gguf_control import layout,hf_row_order
from price_q4_endpoint import GG
from qgroup_study import GPU
from score_mistral_anchor import anchor_skeleton,MistralRotaryEmbedding

LIB='456295990f954ebece84ea651d47bec46eb2e13d01f397d921ec3c9897edd490'


class Weights:
    def __init__(self,path,lib):
        if sha256_file(path)!=GG or sha256_file(lib)!=LIB:raise ValueError('wrong GGUF or ggml')
        self.spec=layout(); self.reader=gguf.GGUFReader(str(path))
        self.ts={t.name:t for t in self.reader.tensors}
        if (len(self.reader.tensors)!=291 or set(self.ts)!={v[0] for v in self.spec.values()}
                or Counter(t.tensor_type.name for t in self.ts.values())!={'Q4_K':193,'Q6_K':33,'F32':65}):
            raise ValueError('wrong GGUF graph')
        self.lib=ct.CDLL(str(lib)); self.audit={}
        for k in ('q4','q6'):
            fn=getattr(self.lib,'dequantize_row_'+k+'_K')
            fn.argtypes=(ct.c_void_p,ct.c_void_p,ct.c_int64);fn.restype=None

    def tensor(self,name):
        wire,shape,heads=self.spec[name];t=self.ts[wire];kind=t.tensor_type.name
        if name in self.audit or tuple(t.shape[::-1])!=shape:raise ValueError('bad or duplicate tensor')
        h=sha256(); data=t.data
        if len(shape)==1:
            if kind!='F32' or data.dtype!=np.float32 or not np.isfinite(data).all():raise ValueError('bad norm')
            h.update(data); val=torch.from_numpy(data.copy()).cuda()
        else:
            rows,cols=shape
            dec,size={'Q4_K':(Q4_K,144),'Q6_K':(Q6_K,210)}[kind]
            if data.dtype!=np.uint8 or data.shape!=(rows,cols//256*size):raise ValueError('bad block stride')
            fn={'Q4_K':self.lib.dequantize_row_q4_K,'Q6_K':self.lib.dequantize_row_q6_K}[kind]
            val=torch.empty(shape,device='cuda',dtype=torch.float32)
            for start in range(0,rows,128):
                part=np.ascontiguousarray(data[start:start+128])
                out=np.empty((len(part),cols),dtype='f4')
                fn(part.ctypes.data,out.ctypes.data,out.size)
                other=dec.dequantize_blocks(part.reshape(-1,size)).reshape(out.shape)
                if not np.isfinite(out).all() or not np.array_equal(out,other):raise ValueError('native/vendor mismatch '+wire)
                h.update(out); val[start:start+len(out)].copy_(torch.from_numpy(out))
            if heads:val=val[torch.from_numpy(hf_row_order(rows,heads)).cuda()]
        self.audit[name]=[wire,kind,int(val.numel()),h.hexdigest()]
        return val


class Engine:
    def linear(self,name,x,arm):
        return linear(x,self.active[name])


@torch.inference_mode()
def run(a):
    cg=cgroup(4); idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ids=np.frombuffer(bound_bytes(a.inputs,CAL_INPUT,32768),'<i8').reshape(64,64)
    bank=Weights(a.gguf,a.lib);engine=Engine()
    ix={n:{'shape':list(v[1])} for n,v in bank.spec.items() if not n.endswith('.weight')}
    net,state,order,shared,cfg=anchor_skeleton(ix,engine)
    for n in sorted(shared):
        parent,key=n.rsplit('.',1)
        setattr(net.get_submodule(parent),key,torch.nn.Parameter(bank.tensor(n),requires_grad=False))
    net.model.rotary_emb=MistralRotaryEmbedding(cfg,device='cuda');net.eval()
    layers=list(net.model.layers);norm=net.model.norm
    net.model.norm=torch.nn.Identity();net.model.config.num_hidden_layers=1
    hidden=net.model.embed_tokens(torch.from_numpy(ids.copy()).cuda())
    for i,layer in enumerate(layers):
        family=order[7*i:7*i+7];engine.active={n:bank.tensor(n) for n in family}
        net.model.layers=torch.nn.ModuleList([layer]);layer.self_attn.layer_idx=0;state.names.clear()
        result=net.model(inputs_embeds=hidden,use_cache=False)
        if state.names!=family or result.past_key_values is not None:raise ValueError('invalid traversal')
        hidden=result.last_hidden_state;del engine.active
        print('quality layer',i,flush=True)
    if set(bank.audit)!=set(bank.spec):raise ValueError('incomplete source')
    pin=compact(net,norm,hidden,ids,a.out/'graph.npz')
    save(a.out/'result.json',dict(inputs=CAL_INPUT,gguf=GG,lib=LIB,tensors=bank.audit,torch=str(torch.__version__),
         gpu=GPU,idle=idle,scope=cg.name,events=(cg/'memory.events').read_text(),host_peak=int((cg/'memory.peak').read_text()),
         gpu_peak=torch.cuda.max_memory_reserved(),output=pin))


def compact(net,norm,hidden,ids,path):
    known=[];last=[];lz=[];top=[]
    for j in range(0,64,2):
        y=net.lm_head(norm(hidden[j:j+2])).cpu().numpy()
        if not np.isfinite(y).all():raise ValueError('nonfinite scores')
        d=y.astype('f8');m=d.max(-1);lz.extend(m+np.log(np.exp(d-m[:,:,None]).sum(-1)))
        known.extend(np.take_along_axis(y[:,:63],ids[j:j+2,1:,None],-1)[:,:,0].copy())
        last.extend(y[:,-1].copy());top.extend(y.argmax(-1).astype('<u2'))
    with path.open('xb') as f:np.savez_compressed(f,known=known,last=last,lz=lz,top=top)
    return sha256_file(path)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','gguf','lib','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
