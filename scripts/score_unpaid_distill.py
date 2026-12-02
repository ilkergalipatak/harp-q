"""Frozen, label-free logit distillation for rank-eight unpaid up; not a serving benchmark."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear

from anchor_device import attach_shared
from audit_ffn_floor import MANIFEST,read
from budget_scope import cgroup,save
from harpq import mixtral_wsl as wsl
from harpq.conditional_up import VBANK
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gguf_control import inventory_digest
from harpq.mistral_packing import native_checksum
from harpq.refinement_regret import QUOTA
from harpq.unpaid_distill import GRID,HEAD,encode,decode,fit_choice
from harpq.v4_language_map import FIRST,LAST
from harpq.v4_prefix import frame,open_frame
from harpq.w4_activation import CATALOG
from qgroup_study import CRC,GPU
from score_gguf_control import Weights,GG
from score_mistral_anchor import anchor_skeleton,MistralRotaryEmbedding
from score_split_purchase import network

DESC=sha256(b'HARP-Q-private/distill-up/v1/rank8/little-f16/embedded').digest()
INVENTORY='214c1c04177019a436740502234557a2e5ccf58e6bd28f8a35921290aeb850b4'


def fit_basis(x,delta):
    x=x.reshape(-1,4096).double()
    val,u=torch.linalg.eigh(x@x.T);val=val[-8:]
    if val.min()<=0:raise ValueError('degenerate basis')
    b=(x.T@u[:,-8:])/val.sqrt()
    b=b*b[b.abs().argmax(0),torch.arange(8,device='cuda')].sign()
    if (x.T@(x@b)-b*val).norm()>1e-8*(b*val).norm():raise ValueError('PCA mismatch')
    b=b.half();c=(delta.double()@b.double()).half()
    return b,c


def records(e,n,i,b,c,source,pin,crc,gain):
    # Physical row order, not ordinary logical GEMM order. The price test uses
    # complete real parent bodies and canonical 4096-byte framing, not estimates.
    if source is not None:blob=bound_bytes(source,pin,320000)
    else:blob=None
    bs=[];cs=[];raw=bytearray();pos=0;framed=0;maxrec=0;dig=sha256()
    for j in range(112):
        size=HEAD.size+2048+(1024 if j<64 else 0)
        item=(encode(i,j,e.uh[j],b[64*j:64*j+64] if j<64 else None,c[128*j:128*j+128])
              if blob is None else blob[pos:pos+size])
        bj,cj=decode(item,i,j,e.uh[j]);pos+=size;raw.extend(item)
        if bj is not None:bs.append(bj)
        cs.append(cj)
        material=encode(i,j,e.uh[j],bj,(cj.astype('f4')*gain).astype('<f2'))
        body=e.parent_bodies[j]+material;fname='study-distill.'+n
        f=frame(fname,128*j,0,0,DESC,DESC,body,crc)
        if len(f)!=37*4096 or open_frame(f,fname,128*j,0,0,DESC,DESC,len(body),crc)!=body:
            raise ValueError('real parent exceeds price or fails authentication')
        dig.update(sha256(f).digest());framed+=len(f);maxrec=max(maxrec,len(material))
    if blob is not None and pos!=len(blob):raise ValueError('extra record')
    b=torch.from_numpy(np.concatenate(bs)).cuda().float()
    c=torch.from_numpy(np.concatenate(cs)).cuda()[e.inv].float()
    return bytes(raw),b,c,[pos,framed,maxrec,dig.hexdigest()]


def outputs(nets,norms,hs,keys,out,ids,suffix):
    losses={k:[] for k in keys}; witness={}; parts={}
    sr={}
    for j in range(0,len(ids),2):
        def logits(k):
            t=int(k!='teacher')
            return nets[t][0].lm_head(norms[t](hs[k][j:j+2]))
        teacher=logits('teacher');t=teacher.double().log_softmax(-1);p=t.exp()
        zero=logits('zero')
        if not torch.equal(zero,logits('stock')):raise ValueError('zero correction changed stock scores')
        for k in keys:
            y=zero if k=='zero' else logits(k);s=y.double().log_softmax(-1)
            loss=(p*(t-s)).sum(-1)
            if not torch.isfinite(loss).all() or loss.min() < -1e-10:raise ValueError('invalid KL')
            losses[k].extend(loss.cpu().tolist())
            if j==0:witness[k]=y[0,16].cpu().numpy().copy()
        if j==0:witness['teacher']=teacher[0,16].cpu().numpy().copy()
        if suffix:
            target=torch.from_numpy(ids[j:j+2,17:].copy()).cuda().unsqueeze(-1)
            for k in ('teacher',*keys):
                raw=(teacher if k=='teacher' else logits(k))[:,16:63]
                for label,v in [('chosen',raw.gather(-1,target).squeeze(-1)),('lz',torch.logsumexp(raw.double(),-1)),
                                ('top',raw.argmax(-1).to(torch.int32))]:
                    sr.setdefault(k+'_'+label,[]).extend(v.cpu().numpy())
    if suffix:
        with (out/'visible.npz').open('xb') as f:np.savez_compressed(f,**sr)
        parts['visible']=sha256_file(out/'visible.npz')
    with (out/'probe.npz').open('xb') as f:np.savez_compressed(f,**witness)
    return losses,parts


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    train=a.stage=='fit';pin=FIRST if train else LAST
    rows=16
    ids=np.frombuffer(bound_bytes(a.inputs,pin,rows*64*8),'<i8').reshape(rows,64)
    index=read(a.pack/'manifest.json',MANIFEST)['matrices'];act=read(a.fit,CATALOG,3<<20)
    if act['format']!='B1-T1-ACT-1' or sha256_file(a.lib)!=CRC:raise ValueError('wrong stock sources')
    crc=native_checksum(a.lib);bank=Weights(a.gguf,a.ggml);a.vpin=VBANK;a.phase='distill'
    prior=None if train else read(a.source/'result.json',a.pin,2<<20)
    if prior and (prior['inputs']!=FIRST or prior['stage']!='fit'):raise ValueError('unregistered fit')
    chosen=None if train else prior['choice']
    arms=['stock','zero',*(GRID if train else ('local','frozen'))]
    multipliers={'zero':(0.,)*4,**(GRID if train else {'local':GRID['local'],'frozen':GRID[chosen]})}
    factors={};price={}
    def adjust(e,n,x,k,y):
        i=int(n.split('.')[2])
        if k=='stock':
            if train:
                b,c=fit_basis(x,e.conv[n].double()-e.weights[n][0].double())
                b=b.cpu().numpy();c=c[e.perm].cpu().numpy()
            else:b=c=None
            name=f'L{i:02d}.fac'
            body,e.b,e.c,price[str(i)]=records(e,n,i,b,c,None if train else a.source/name,
                None if train else prior['factors'][name],crc,1. if train else GRID[chosen][i//8])
            if train:
                with (a.out/name).open('xb') as f:f.write(body)
            factors[name]=sha256(body).hexdigest()
            return y
        # Fold the gain inside serialized FP16 coefficients, not as a free
        # extra runtime multiplier. Paid rows are replaced by the stock W4 dot.
        coeff=(e.c*multipliers[k][i//8]).half().float()
        return y+linear(x@e.b,coeff)
    class Net(network(a,arms,{k:(QUOTA,True) for k in arms},group_width=128,unpaid_up=adjust)):
        def save_up_bodies(self,parts):self.parent_bodies=parts
        def linear(self,n,x,k):
            if k=='teacher':return linear(x,self.conv[n])
            return super().linear(n,x,k)
    e=Net();h=attach_shared(a.shared,index,e);q=anchor_skeleton(index,e);qn=q[0]
    for n in sorted(q[3]):
        parent,key=n.rsplit('.',1);setattr(qn.get_submodule(parent),key,torch.nn.Parameter(bank.tensor(n),requires_grad=False))
    qn.model.rotary_emb=MistralRotaryEmbedding(q[4],device='cuda');qn.eval()
    nets=[q[:2],h[:2]];layers=[];norms=[];ins=[]
    for net,st in nets:
        layers.append(list(net.model.layers));norms.append(net.model.norm);net.model.norm=torch.nn.Identity()
        net.model.config.num_hidden_layers=1;ins.append(net.model.embed_tokens(torch.from_numpy(ids.copy()).cuda()))
    hs={k:ins[int(k!='teacher')] for k in ['teacher',*arms]}
    for i in range(32):
        family=h[2][i*7:i*7+7];e.weights={};e.conv={}
        for n in family:e.load(n,index[n],a.pack,crc,act['matrices']);e.conv[n]=bank.tensor(n)
        for j,(net,_) in enumerate(nets):
            layer=layers[j][i];layer.self_attn.layer_idx=0;net.model.layers=torch.nn.ModuleList([layer])
        for k in hs:
            net,st=nets[int(k!='teacher')];st.names.clear();st.prefix=k
            ob=net.model(inputs_embeds=hs[k],use_cache=False)
            if st.names!=family or ob.past_key_values is not None:raise ValueError('incomplete graph')
            hs[k]=ob.last_hidden_state
        del e.weights,e.conv,e.parent_bodies
        print(a.stage,'layer',i,flush=True)
    if inventory_digest(bank.audit)!=INVENTORY:raise ValueError('wrong teacher')
    loss,parts=outputs(nets,norms,hs,tuple(multipliers),a.out,ids,a.stage=='suffix')
    if train:chosen=fit_choice({k:np.array(loss[k])[:,16:].mean(1) for k in GRID})
    save(a.out/'result.json',dict(stage=a.stage,inputs=pin,fit_source=None if train else a.pin,choice=chosen,factors=factors,
        price=price,loss=loss,probe=sha256_file(a.out/'probe.npz'),parts=parts,inventory=INVENTORY,gguf=GG,
        proof=e.proof,gpu=GPU,idle=idle,scope=cg.name,events=(cg/'memory.events').read_text(),
        host_peak=int((cg/'memory.peak').read_text()),gpu_peak=torch.cuda.max_memory_reserved()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','gguf','ggml'):p.add_argument(n,type=Path)
    p.add_argument('stage',choices=['fit','hold','suffix']);p.add_argument('--source',type=Path);p.add_argument('--pin')
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
