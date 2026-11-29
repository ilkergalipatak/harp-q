"""Source-masked GPU fitting or scoring. No stock model or holdout tuning in this process."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear
from harpq import mixtral_wsl as wsl
from harpq.k_fill import fit_offsets,encode_offset,decode_offset
from harpq.k_tail import visible_files
from harpq.lazy_experts import bound_bytes
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.mistral_quality import token_losses
from k_anchor_device import Engine
from prepare_k_anchor import ROLES
from run_anchor_allocation import panel,write
from run_k_anchor import attach_k_model,MANIFEST,GPU,LIB
from run_k_tail import CERT

POLICY='0535bf9e260a5f89f00ea80b2002e19ccbbd7670274d86cc3b576faa7c3f84a6'
SEAL='3cd40cabbd176dd6ef6967fef7beff3d08145ccdba2179a37ad6744d800016dd'


class Fill(Engine):
    def linear(self,name,x,mode):
        n=self.mapping[name]
        if n not in self.drop or mode=='full':return super().linear(name,x,'full')
        parent=self.index[n]['sha'][1]
        if mode in ('fit','probe'):
            base=self.matrix(n,2);y=linear(x,base)
            residual=linear(x,self.matrix(n,3)-base).flatten(0,-2).double()
            slope=linear(x,self.matrix(n,2,row_offset=1.)-base).flatten(0,-2).double()
            c=(residual*slope).sum(0).cpu().numpy();e=slope.square().sum(0).cpu().numpy()
            if mode=='probe':
                # Full third plane is a counterfactual label only. Propagate the original base output.
                blob=bound_bytes(self.fit/(n+'.kfill'),self.coeff[n],65536)
                beta=decode_offset(blob,n,parent,self.index[n]['shape'][0])
                energies={}
                for arm,d in [('half',-.5),('learned',torch.from_numpy(beta).cuda())]:
                    applied=linear(x,self.matrix(n,2,row_offset=d)-base).flatten(0,-2).double()
                    energies[arm]=(residual-applied).square().sum(0).cpu().numpy()
                with (self.out/(n+'.npz')).open('xb') as f:
                    np.savez(f,residual=residual.square().sum(0).cpu().numpy(),cross=c,energy=e,**energies)
                return y
            beta=fit_offsets(c,e)
            dst=self.out/(n+'.kfill')
            with dst.open('xb') as f:f.write(encode_offset(n,parent,beta))
            with (self.out/(n+'.npz')).open('xb') as f:np.savez(f,cross=c,energy=e)
            self.coeff[n]=sha256_file(dst)
            return y
        beta=None
        if mode=='half':beta=-.5
        if mode=='learned':
            p=self.fit/(n+'.kfill')
            # Optional for execution; the evidence run separately requires every sidecar.
            if p.exists():
                blob=bound_bytes(p,self.coeff[n],65536)
                v=decode_offset(blob,n,parent,self.index[n]['shape'][0])
                beta=torch.from_numpy(v).cuda()
                self.side.append([n,len(blob),beta.nbytes])
        return linear(x,self.matrix(n,2,row_offset=beta))


@torch.inference_mode()
def run(a,engine_type=Fill,seal_sha=SEAL):
    tag=a.mode;training=tag=='fit';fitted=tag in ('learned','probe')
    if (not any(l.split()[4]==str(a.parent) and ' - tmpfs ' in l
            for l in Path('/proc/self/mountinfo').read_text().splitlines()) or
            any(p.exists() for p in a.hidden) or sha256_file(a.lib)!=LIB):
        raise ValueError('unmasked source or changed library')
    wsl.verify_cuda_mask(GPU);idle=wsl.check_idle(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    manifest=json.loads(bound_bytes(a.packs/'manifest.json',MANIFEST,1<<20))
    pol=json.loads(bound_bytes(a.policy,POLICY,65536));drop=pol['omit']
    cert=json.loads(bound_bytes(a.cert,CERT,1<<20))
    if (pol['manifest']!=MANIFEST or cert['manifest']!=MANIFEST or len(cert['hashes'])!=485 or
            len(drop)!=16 or sorted(p.name for p in a.packs.iterdir())!=
            visible_files(manifest,[] if tag in ('fit','full','probe') else drop)):
        raise ValueError('wrong packet view')
    split='fit' if training else 'screen';seal=json.loads(bound_bytes(a.panels/'seal.json',seal_sha,65536))
    if sorted(p.name for p in a.panels.iterdir())!=sorted(['seal.json',split+'.npy']):
        raise ValueError('wrong text view')
    if fitted:
        fit=json.loads(bound_bytes(a.fit/'fit.json',a.fit_sha,1<<20))
        if fit['policy']!=POLICY or fit['seal']!=seal_sha or sorted(fit['coeff'])!=drop:raise ValueError('unbound fit')
    elif a.fit.exists():raise ValueError('unneeded side packets visible')
    a.out.mkdir(mode=0o700)
    mapping={f'model.layers.{i}.{v}':f'blk.{i}.{k}.weight' for i in range(32) for k,v in ROLES.items()}
    e=engine_type(a.packs,manifest['index'],mapping,native_checksum(a.lib))
    e.drop=set(drop);e.fit=a.fit;e.out=a.out;e.coeff=fit['coeff'] if fitted else {};e.side=[]
    net,state,order=attach_k_model(a.packs,manifest,e);aux=e.traffic.copy();e.reset()
    ids=panel(a.panels/(split+'.npy'),seal[split]['file'],32 if training else 64)
    x=torch.from_numpy(ids[:,:-1].copy()).cuda();state.prefix=tag
    logits=net(input_ids=x,use_cache=False)
    if state.names!=order or logits.past_key_values is not None:raise ValueError('wrong forward')
    scores=logits.logits
    if scores.shape!=(len(ids),64,32000):raise ValueError('incomplete scores')
    labels=torch.from_numpy(ids[:,1:].copy()).cuda()
    rows=[]
    for i in range(0,len(ids),4):
        z=scores[i:i+4].double()
        rows.append((torch.logsumexp(z,-1)-z.gather(-1,labels[i:i+4,:,None]).squeeze(-1)).cpu().numpy())
    loss=token_losses(scores.cpu().numpy(),ids[:,1:])
    np.testing.assert_allclose(loss,np.concatenate(rows),atol=1e-11,rtol=0)
    if tag=='learned' and sorted(s[0] for s in e.side)!=drop:raise ValueError('side packet fallback in measurement')
    p=a.out/'loss.npy'
    with p.open('xb') as f:np.save(f,loss,allow_pickle=False)
    write(a.out/(tag+'.json'),dict(tag=tag,seal=seal_sha,policy=POLICY,manifest=MANIFEST,cert=CERT,
          panel=seal[split]['file'],gpu=GPU,idle=idle,traffic=e.traffic,side=e.side,aux=aux,coeff=e.coeff,
          loss=sha256_file(p),windows=loss.mean(1).tolist(),fit=a.fit_sha if fitted else None,
          **({'details':e.details} if hasattr(e,'details') else {})))
    print(tag,sha256_file(a.out/(tag+'.json')),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('fit','full','base','half','learned','probe'))
    for n in ('parent','packs','panels','cert','policy','lib','fit','out'):p.add_argument(n,type=Path)
    p.add_argument('hidden',nargs=3,type=Path);p.add_argument('--fit-sha')
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
