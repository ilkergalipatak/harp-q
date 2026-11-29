"""Select a fixed selective-read policy on training text and score it on locked inputs."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from harpq import mixtral_wsl as wsl
from harpq.integrity import sha256_file
from harpq.k_tail import select_tails,visible_files
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.mistral_quality import token_losses
from k_anchor_device import Engine
from prepare_k_anchor import ROLES
from run_anchor_allocation import panel,write
from run_k_anchor import attach_k_model,MANIFEST,GPU,LIB

CERT='0f01a0b2daa907c24b5b2655b60367a86c5bf29992881e838c06aef9d2fc7519'


class Selective(Engine):
    def linear(self,name,x,omit):
        return super().linear(name,x,'short' if self.mapping[name] in omit else 'full')


@torch.inference_mode()
def run(a):
    if (not any(l.split()[4]==str(a.parent) and ' - tmpfs ' in l
                for l in Path('/proc/self/mountinfo').read_text().splitlines()) or
        any(p.exists() for p in a.hidden) or sha256_file(a.lib)!=LIB or a.parent not in a.packs.parents):
        raise ValueError('source/corpus isolation or CRC library')
    if a.mode=='fit' and any((a.panels/(k+'.npy')).exists() for k in ('wiki','play')):
        raise ValueError('holdouts visible during selection')
    wsl.verify_cuda_mask(GPU);idle=wsl.check_idle(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    m=json.loads(bound_bytes(a.packs/'manifest.json',MANIFEST,1<<20))
    if a.mode=='holdout':
        p=json.loads(bound_bytes(a.choice,a.choice_sha,65536))
        if p['seal']!=a.seal or p['manifest']!=MANIFEST or (a.panels/'fit.npy').exists():
            raise ValueError('wrong frozen policy or visible training set')
        omit={'full':[],'chosen':p['omit'],'control':p['control']}[a.arm]
        visible=sorted(f.name for f in a.packs.iterdir())
        if visible!=visible_files(m,omit):raise ValueError('incorrect physical packet view')
    cert=json.loads(bound_bytes(a.cert,CERT,1<<20))
    if cert['manifest']!=MANIFEST or len(cert['hashes'])!=485:raise ValueError('not certified')
    splits=json.loads(bound_bytes(a.panels/'seal.json',a.seal,65536))
    mapping={f'model.layers.{i}.{v}':f'blk.{i}.{k}.weight' for i in range(32) for k,v in ROLES.items()}
    e=Selective(a.packs,m['index'],mapping,native_checksum(a.lib))
    compact=getattr(a,'packed_vocabulary',False)
    if compact:
        if a.mode!='holdout' or a.arm!='full':raise ValueError('vocabulary replay expects the full control')
        from k_aux_device import PackedAux
    net,state,order=attach_k_model(a.packs,m,e,PackedAux if compact else None);aux=e.traffic.copy()
    names=sorted(n for n in mapping.values() if m['index'][n]['kind']=='Q6_K')
    if len(names)!=32:raise ValueError('wrong tail inventory')
    a.out.mkdir(mode=0o700)
    if a.mode=='holdout':
        write(a.out/'view.json',dict(arm=a.arm,policy=a.choice_sha,visible=visible,omit=omit))
    def evaluate(split,tag,omit):
        ids=panel(a.panels/(split+'.npy'),splits[split]['file'],32 if split=='fit' else 64)
        x=torch.from_numpy(ids[:,:-1].copy()).cuda();lab=torch.from_numpy(ids[:,1:].copy()).cuda()
        e.reset();state.prefix=frozenset(omit);state.names.clear()
        y=net(input_ids=x,use_cache=False)
        if y.past_key_values is not None or state.names!=order or y.logits.shape!=(len(ids),64,32000):
            raise ValueError('incomplete Mistral forward')
        per=[]
        for i in range(0,len(ids),4):
            z=y.logits[i:i+4].double()
            per.append((torch.logsumexp(z,-1)-z.gather(-1,lab[i:i+4,:,None]).squeeze(-1)).cpu().numpy())
        loss=token_losses(y.logits.cpu().numpy(),ids[:,1:]);other=np.concatenate(per)
        if not np.isfinite(other).all() or np.max(np.abs(other-loss))>1e-11:raise ValueError('cross entropy drift')
        p=a.out/(tag+'.npy')
        with p.open('xb') as f:np.save(f,loss,allow_pickle=False)
        rec=dict(split=split,tag=tag,omit=sorted(omit),panel=splits[split]['file'],targets=sha256_file(p),
                 windows=other.mean(1).tolist(),traffic=e.traffic,aux=aux,seal=a.seal,manifest=MANIFEST,
                 gpu=GPU,idle=idle,certificate=CERT)
        if compact:rec['vocabulary']=[[mod.expanded_rows,mod.peak_rows] for mod in (net.model.embed_tokens,net.lm_head)]
        write(a.out/(tag+'.json'),rec)
        print(split,tag,'completed',flush=True)
        return loss.mean(1)
    if a.mode=='fit':
        full=evaluate('fit','full',[])
        singles={n:evaluate('fit',n,[n]) for n in names}
        omit,other,pred=select_tails(full,singles)
        rec=dict(omit=omit,control=other,predicted=pred,seal=a.seal,manifest=MANIFEST,
                 fit={n:sha256_file(a.out/(n+'.json')) for n in ['full',*names]})
        p=a.out/'policy.json';write(p,rec);print('FROZEN',sha256_file(p),flush=True)
        evaluate('fit','joint',omit)
    else:
        for cohort in ('wiki','play'):
            evaluate(cohort,cohort+'-'+a.arm,omit)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['fit','holdout'])
    for n in ('parent','packs','cert','lib','panels','out'):p.add_argument(n,type=Path)
    p.add_argument('seal');p.add_argument('hidden',nargs=3,type=Path)
    p.add_argument('--choice',type=Path);p.add_argument('--choice-sha')
    p.add_argument('--arm',choices=['full','chosen','control']);p.add_argument('--packed-vocabulary',action='store_true')
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
