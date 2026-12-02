"""Independent dense expansion on histories already emitted by the compressed worker."""
import argparse
from pathlib import Path

import numpy as np
import torch
from anchor_device import attach_shared
from attention_funded_bands import variant
from audit_ffn_floor import MANIFEST, read
from budget_scope import cgroup, save
from harpq import mixtral_wsl as wsl
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import PACKED
from harpq.mistral_packing import native_checksum
from harpq.w4_activation import CATALOG
from qgroup_study import CRC,GPU


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    ids=np.frombuffer(bound_bytes(a.history,a.pin,2*27*8),'<i8').reshape(2,-1)
    if ids.shape[1] not in (19,27):raise ValueError('unknown oracle horizon')
    if ids.min()<0 or ids.max()>=32000 or sha256_file(a.lib)!=CRC:raise ValueError('bad oracle input')
    ix=read(a.pack/'manifest.json',MANIFEST)['matrices'];fit=read(a.fit,CATALOG,3<<20)['matrices']
    arm=a.arm;a.refit_pin=PACKED;a.isolate=False;a.ladder=arm=='wide30'
    if a.ladder:
        from score_leaf_ladder import ladder
        e=ladder(a)()
    else:e=variant(a,(arm,))()
    crc=native_checksum(a.lib)
    net,state,order,_,_=attach_shared(a.shared,ix,e);layers=list(net.model.layers);norm=net.model.norm
    net.model.norm=torch.nn.Identity();net.model.config.num_hidden_layers=1
    h=net.model.embed_tokens(torch.from_numpy(ids.copy()).cuda());r=[]
    for i,layer in enumerate(layers):
        family=order[7*i:7*i+7];e.weights={}
        for n in family:e.load(n,ix[n],a.pack,crc,fit)
        net.model.layers=torch.nn.ModuleList([layer]);layer.self_attn.layer_idx=0
        state.names.clear();state.prefix=arm;out=net.model(inputs_embeds=h,use_cache=False)
        if out.past_key_values is not None or state.names!=family:raise ValueError('incomplete oracle graph')
        h=out.last_hidden_state;r.append(e.witness[f'L{i:02d}_'+('wide30_rank' if a.ladder else 'routes')])
        del e.weights
        print('oracle layer',i,flush=True)
    z=net.lm_head(norm(h)).cpu().numpy();routes=np.stack(r,axis=2)
    if not np.isfinite(z).all() or z.shape!=(*ids.shape,32000) or routes.shape!=(*ids.shape,32,30 if a.ladder else 23):raise ValueError('oracle shape')
    f=a.out/'reference.npz'
    with f.open('xb') as fp:np.savez_compressed(fp,logits=z,routes=routes)
    save(a.out/'result.json',dict(history=a.pin,output=sha256_file(f),bank=PACKED,manifest=MANIFEST,
         scope=cg.name,events=(cg/'memory.events').read_text(),gpu=GPU,idle=idle,arm=arm))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('history','pack','shared','lib','fit','out','bank','side','maps','refit'):p.add_argument(n,type=Path)
    p.add_argument('pin');p.add_argument('--arm',choices=('w6-23','wide30'),default='w6-23');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
