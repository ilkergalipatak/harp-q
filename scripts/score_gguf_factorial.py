"""Reciprocal whole-role interventions on the same eager graph; diagnosis only."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear
from anchor_device import attach_shared
from audit_ffn_floor import MANIFEST,read
from budget_scope import cgroup,save
from harpq import mixtral_wsl as wsl
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gguf_control import ARMS,conventional_ffn
from harpq.mistral_packing import native_checksum
from harpq.refinement_regret import QUOTA
from harpq.w4_activation import CATALOG
from qgroup_study import CRC,GPU
from score_gguf_control import Weights,compact,GG,LIB
from score_mistral_anchor import anchor_skeleton,MistralRotaryEmbedding
from score_split_purchase import network


@torch.inference_mode()
def run(a):
    cg=cgroup(4); idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ids=np.frombuffer(bound_bytes(a.inputs,CAL_INPUT,32768),'<i8').reshape(64,64)
    index=read(a.pack/'manifest.json',MANIFEST)['matrices'];fit=read(a.fit,CATALOG,3<<20)
    if fit['format']!='B1-T1-ACT-1' or sha256_file(a.lib)!=CRC:raise ValueError('wrong incumbent')
    crc=native_checksum(a.lib);bank=Weights(a.gguf,a.ggml);a.phase='factorial';a.vpin=VBANK
    arms=[''.join(map(str,k)) for k in ARMS];policy={k:(QUOTA,True) for k in arms}
    def weights(e,n,k):
        if a.ffn and conventional_ffn(n,k):
            w=e.conventional[n]
            if n.endswith('gate_proj'):return {'diag':w}
            if n.endswith('up_proj'):return [w,w]  # Same output at every rank; still rank the actual gate*up for H down.
        return e.weights[n]
    class Mixed(network(a,arms,policy,group_width=128,weight_for=weights)):
        def linear(self,n,x,arm):
            if a.ffn:
                if n.endswith('down_proj') and conventional_ffn(n,arm):
                    return linear(x,self.conventional[n])
                return super().linear(n,x,arm)
            idx=1 if '.self_attn.' in n else 2
            if arm[idx]=='1':return super().linear(n,x,arm)
            return linear(x,self.conventional[n])
    e=Mixed();h=attach_shared(a.shared,index,e);q=anchor_skeleton(index,e)
    if q[2]!=h[2]:raise ValueError('different graph inventory')
    order=h[2];gnet=q[0]
    for n in sorted(q[3]):
        parent,key=n.rsplit('.',1)
        setattr(gnet.get_submodule(parent),key,torch.nn.Parameter(bank.tensor(n),requires_grad=False))
    gnet.model.rotary_emb=MistralRotaryEmbedding(q[4],device='cuda');gnet.eval()
    nets=[q[:2],h[:2]];layers=[];norms=[];initial=[]
    for net,st in nets:
        layers.append(list(net.model.layers));norms.append(net.model.norm)
        net.model.norm=torch.nn.Identity();net.model.config.num_hidden_layers=1
        initial.append(net.model.embed_tokens(torch.from_numpy(ids.copy()).cuda()))
    def aux(k):return 1 if a.ffn else int(k[0])
    hs={k:initial[aux(k)] for k in arms}
    for i in range(32):
        family=order[7*i:7*i+7];e.weights={};e.conventional={}
        for n in family:
            e.load(n,index[n],a.pack,crc,fit['matrices']);e.conventional[n]=bank.tensor(n)
        for j,(net,st) in enumerate(nets):
            layer=layers[j][i];net.model.layers=torch.nn.ModuleList([layer]);layer.self_attn.layer_idx=0
        for k in arms:
            net,st=nets[aux(k)];st.names.clear();st.prefix=k
            ob=net.model(inputs_embeds=hs[k],use_cache=False)
            if st.names!=family or ob.past_key_values is not None:raise ValueError('incomplete traversal')
            hs[k]=ob.last_hidden_state
        del e.weights,e.conventional
        print('factorial layer',i,flush=True)
    pins={k:compact(nets[aux(k)][0],norms[aux(k)],hs[k],ids,a.out/(k+'.npz')) for k in arms}
    save(a.out/'result.json',dict(inputs=CAL_INPUT,gguf=GG,lib=LIB,tensors=bank.audit,manifest=MANIFEST,fit=CATALOG,
         vbank=VBANK,reference_bytes=e.proof,routes=e.routes,pins=pins,gpu=GPU,idle=idle,scope=cg.name,
         events=(cg/'memory.events').read_text(),host_peak=int((cg/'memory.peak').read_text()),
         gpu_peak=torch.cuda.max_memory_reserved(),factors='gate-up-down' if a.ffn else 'aux-attention-ffn'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','gguf','ggml'):p.add_argument(k,type=Path)
    p.add_argument('--ffn',action='store_true');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
