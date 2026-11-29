"""Independent untimed dense/no-KV reference for every position of the two development histories."""
import argparse,json
from io import BytesIO
from pathlib import Path
import numpy as np
import torch
from harpq import mixtral_wsl as wsl
from harpq.anchor_allocation import load_table
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from run_anchor_allocation import Mapped,write,CAL
from audit_anchor_confirmation import GPU,MANIFEST,check_table
from audit_anchor_decode import QUALITY
from score_mistral_anchor import attach_model
from screen_mistral_gram import LIB


@torch.inference_mode()
def run(a):
    idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    q=json.loads(bound_bytes(a.quality,QUALITY,65536));index=json.loads(bound_bytes(a.packs/'manifest.json',MANIFEST,1<<20))['matrices']
    sha=q['tables']['chosen'];t=bound_bytes(a.table,sha,224)
    if not q['verdict']['advance'] or check_table(index,t,4,1)!=q['bill'] or sha256_file(a.crc)!=LIB:raise ValueError('provenance')
    e=Mapped(a.packs,index,native_checksum(a.crc))
    net,state,order,_,_=attach_model(a.model,index,e);state.prefix=load_table(index,t)
    cal=np.load(BytesIO(bound_bytes(a.cal,CAL,65536)),allow_pickle=False)
    a.out.mkdir(mode=0o700);hashes=[]
    for j in (0,1):
        state.names.clear();e.read=e.payload=e.proof_d2h=0
        y=net(input_ids=torch.tensor([cal[j,:19].tolist()],device='cuda'),use_cache=False)
        scores=y.logits[0].cpu().numpy()
        if scores.shape!=(19,32000) or y.past_key_values is not None or state.names!=order or [e.read,e.payload]!=q['bill']:
            raise ValueError('no-KV oracle incomplete')
        dest=a.out/f'{j}.npy';np.save(dest,scores,allow_pickle=False);hashes.append(sha256_file(dest))
    write(a.out/'result.json',dict(gpu=GPU,idle=idle,cal=CAL,quality=QUALITY,table=sha,files=hashes))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','packs','quality','table','crc','cal','out'):p.add_argument(k,type=Path)
    with wsl.gpu_lock(GPU):run(p.parse_args())
