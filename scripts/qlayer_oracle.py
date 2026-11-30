"""Dense causal reference, same 24 clock inputs; NOT a token-latency measurement."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch
from anchor_device import attach_shared
from harpq import mixtral_wsl as wsl
from harpq.mistral_packing import native_checksum
from qcompact_oracle import GPU,MANIFEST,MAP,PROBE,save,setup,tokens,write
from qlayer_model import BandEngine


@torch.inference_mode()
def run(a):
    idle,_,idx,maps=setup(a);e=BandEngine(a.packs,idx,native_checksum(a.crc))
    e.capture={};e.maps=maps;e.depths={};e.sizes=[472]*32
    net,state,order,_,_=attach_shared(a.shared,idx,e);state.prefix="micro"
    ids=np.stack([tokens(a,k) for k in ("wiki","play")])
    y=net(input_ids=torch.from_numpy(ids).cuda(),use_cache=False)
    if (state.names!=order or len(order)!=224 or len(e.capture)!=32 or e.gate is not None or
        e.read!=sum(sum(idx[n]["size"][:e.depths[n]]) for n in order) or y.logits.shape!=(2,12,32000)):
        raise ValueError("dense causal oracle")
    z=y.logits.cpu().numpy();choices=np.stack([e.capture[i] for i in range(32)],axis=2)
    archives={k:save(a.out,k,z[t],choices[t]) for t,k in enumerate(("wiki","play"))}
    write(a.out/"result.json",dict(archives=archives,gpu=GPU,idle=idle,manifest=MANIFEST,map=MAP,probe=PROBE))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("packs","shared","maps","fit","crc","wiki","play","out"):p.add_argument(k,type=Path)
    with wsl.gpu_lock(GPU):run(p.parse_args())
