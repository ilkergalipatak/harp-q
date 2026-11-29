"""No resident tiers, no KV, dense vocabulary; reconstruct second development history from scratch."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from run_k_aux_memory import MANIFEST,CERT,CAL,Engine,GPU,LIB,ROLES,wsl,attach_k_model,native_checksum,bound_bytes,sha256_file,panel,write


@torch.inference_mode()
def run(a):
    if not any(l.split()[4]==str(a.parent) and ' - tmpfs ' in l for l in Path('/proc/self/mountinfo').read_text().splitlines()) or any(
            p.exists() for p in a.hidden) or sha256_file(a.lib)!=LIB:raise ValueError('sources visible')
    m=json.loads(bound_bytes(a.packs/'manifest.json',MANIFEST,1<<20));cert=json.loads(bound_bytes(a.cert,CERT,1<<20))
    if cert['manifest']!=MANIFEST or len(cert['hashes'])!=485:raise ValueError('missing certificate')
    wsl.verify_cuda_mask(GPU);idle=wsl.check_idle(GPU);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    mapping={f'model.layers.{i}.{v}':f'blk.{i}.{k}.weight' for i in range(32) for k,v in ROLES.items()}
    e=Engine(a.packs,m['index'],mapping,native_checksum(a.lib));net,state,order=attach_k_model(a.packs,m,e)
    ids=panel(a.cal,CAL,16)[1].tolist();aux=e.traffic.copy();rows=[];steps=[]
    for i in range(4):
        e.reset();state.names.clear();state.prefix='full';seq=ids[:16+i]
        ret=net(input_ids=torch.tensor([seq],device='cuda'),use_cache=False)
        if state.names!=order or ret.past_key_values is not None:raise ValueError('incomplete independent forward')
        rows.append(ret.logits[0,-1].cpu().numpy().copy());del ret
        steps.append(dict(seq=seq,traffic=e.traffic.copy()))
    p=a.out/'scores.npy'
    with p.open('xb') as f:np.save(f,np.stack(rows),allow_pickle=False)
    write(a.out/'run.json',dict(seal=MANIFEST,cert=CERT,cal=CAL,aux=aux,steps=steps,scores=sha256_file(p),gpu=GPU,idle=idle))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('parent','packs','cert','cal','lib','out'):p.add_argument(n,type=Path)
    p.add_argument('hidden',nargs=3,type=Path);a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
