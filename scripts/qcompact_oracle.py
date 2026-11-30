"""Independent one-token dense witness, teacher-forced on two fixed natural requests."""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from harpq import mixtral_wsl as wsl
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.qswap import PINS,MAP,choose_layers
from anchor_device import attach_shared
from qswap_model import Trade
from qswap_wire import PROBE,MANIFEST,CRC,GPU,write

def setup(a,*,native_client=None):
    if native_client is None:
        idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    else:
        # The supervisor checks the private MPS server, then authenticates our
        # live context. A Windows idle snapshot is neither available nor evidence.
        import os, platform
        from harpq.anchor_mps import native_only
        native_only(platform.system(),platform.release())
        if ('HARPQ_ADMISSION_FD' not in os.environ or
                os.environ.get('CUDA_MPS_PINNED_DEVICE_MEM_LIMIT')!=native_client+'=2560M'):
            raise ValueError('native client preflight missing')
        wsl.verify_cuda_mask(native_client);idle=None
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if sha256_file(a.crc)!=CRC:raise ValueError("CRC")
    fit=json.loads(bound_bytes(a.fit,PROBE,1<<20));layers=choose_layers(fit["control"],fit["probes"])
    if layers!=[1,24,29,30]:raise ValueError("policy changed")
    index=json.loads(bound_bytes(a.packs/"manifest.json",MANIFEST,1<<20))["matrices"]
    with np.load(BytesIO(bound_bytes(a.maps,MAP,2<<20)),allow_pickle=False) as z:maps=dict(enumerate(zip(z["p"],z["s"])))
    return idle,layers,index,maps

def tokens(a,key):
    ids=np.load(BytesIO(bound_bytes(getattr(a,key),PINS[key],65536)),allow_pickle=False)
    if ids.shape!=(64,65) or ids.dtype!=np.int64:raise ValueError("panel geometry")
    return ids[0,:12].copy()

def save(out,name,logits,choices):
    p=out/(name+".npz")
    with p.open("xb") as f:np.savez_compressed(f,logits=np.stack(logits),choices=np.stack(choices))
    return sha256_file(p)

class Dense(Trade):
    def select(self,i,g,arm,k=472):
        # Save exact ranked IDs independently from the mask consumed by the network.
        mask=super().select(i,g,arm,k);p,s=self.maps[i]
        if arm=="static":ranked=s[:k]
        else:
            perm=torch.from_numpy(p.astype("int64")).cuda()
            scores=g.double().square().index_select(-1,perm).reshape(3584,4).sum(1)
            ranked=scores.argsort(descending=True,stable=True)[:k].cpu().numpy()
        chosen=torch.nonzero(mask.flatten(),as_tuple=True)[0].cpu().numpy()
        active=np.sort(p.reshape(3584,4)[ranked].ravel())
        if not np.array_equal(active,chosen):raise ValueError("oracle decision mismatch")
        self.ranked[i]=np.asarray(ranked,dtype="<u2");return mask

@torch.inference_mode()
def run(a):
    idle,layers,index,maps=setup(a);e=Dense(a.packs,index,native_checksum(a.crc));e.maps=maps
    net,state,order,_,_=attach_shared(a.shared,index,e);archives={}
    for mode in ("dynamic","static"):
        for key in ("wiki","play"):
            logits=[];choices=[];cache=DynamicCache()
            for t,token in enumerate(tokens(a,key)):
                e.plan(mode=="static",472,layers);e.ranked={};state.prefix=mode;state.names.clear()
                y=net(input_ids=torch.tensor([[int(token)]],device="cuda"),past_key_values=cache,use_cache=True)
                if state.names!=order or len(e.ranked)!=32 or y.past_key_values is not cache:raise ValueError("incomplete oracle")
                logits.append(y.logits[0,0].cpu().numpy().copy());choices.append(np.stack([e.ranked[i] for i in range(32)]))
            tag=mode+"-"+key;archives[tag]=save(a.out,tag,logits,choices);print(tag,flush=True)
    write(a.out/"result.json",dict(gpu=GPU,idle=idle,map=MAP,manifest=MANIFEST,probe=PROBE,archives=archives))

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("packs","shared","maps","fit","crc","wiki","play","out"):p.add_argument(k,type=Path)
    with wsl.gpu_lock(GPU):run(p.parse_args())
