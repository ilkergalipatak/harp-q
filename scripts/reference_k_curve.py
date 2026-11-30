"""Untimed independent HARP replay: a single causal FP32 forward per actual served history."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_k_tail import CERT, MANIFEST, bounded, npfile
from harpq.anchor_wire import encode_request, score_events
from harpq.k_requests import PANEL
from k_anchor_device import Engine
from prepare_k_anchor import ROLES
from run_k_anchor import attach_k_model, native_checksum, sha256_file, write, wsl, GPU, LIB


@torch.inference_mode()
def replay(a):
    if (not any(l.split()[4]==str(a.parent) and " - tmpfs " in l
                for l in Path("/proc/self/mountinfo").read_text().splitlines())
            or any(p.exists() for p in a.hidden) or sha256_file(a.lib)!=LIB):
        raise ValueError("oracle source isolation or checksum library")
    m=bounded(a.packs/"manifest.json",MANIFEST);cert=bounded(a.cert,CERT)
    if cert["manifest"]!=MANIFEST or cert["hashes"]!={
        f"{n}/{i}":v for n,t in m["index"].items() for i,v in enumerate(t["float32"],1)
    }:raise ValueError("missing certified FP32 matrices")
    wsl.verify_cuda_mask(GPU);idle=wsl.check_idle(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    mapping={f"model.layers.{i}.{v}":f"blk.{i}.{k}.weight" for i in range(32) for k,v in ROLES.items()}
    e=Engine(a.packs,m["index"],mapping,native_checksum(a.lib));net,state,order=attach_k_model(a.packs,m,e)
    panel=npfile(a.panel,PANEL);files={}
    for row in ((1,3) if a.auth_curve else (0,2)):
        for h in ("common","own"):
            key=f"r{row}-{h}";p=a.wire/f"v0-g2-{key}-packet/stream/raw.json"
            r=json.loads(p.read_bytes());req=encode_request(panel[row].tolist(),48,h)
            c=score_events(r["launch"],r["events"],req,h);seq=panel[row,:16].tolist()+c["last_inputs"][1:]
            e.reset();state.names.clear();state.prefix="full"
            y=net(input_ids=torch.tensor([seq],device="cuda"),use_cache=False)
            if state.names!=order or y.past_key_values is not None or len(order)!=224:
                raise ValueError("incomplete causal model or KV replay")
            bill=[sum(t[i] for t in e.traffic) for i in (2,3)]
            if bill!=[4187357184,4185391104]:raise ValueError("noncanonical full projection traffic")
            scores=y.logits[0,15:].cpu().numpy().copy();del y
            if scores.shape!=(len(c["tokens"]),32000) or not np.isfinite(scores).all():
                raise ValueError("nonfinite or truncated teacher-forced logits")
            fp=a.out/(key+".npy")
            with fp.open("xb") as f:np.save(f,scores,allow_pickle=False)
            files[key]=dict(file=sha256_file(fp),raw=sha256_file(p),seq=seq,bill=bill)
            print("replayed",key,len(scores),flush=True)
    write(a.out/"proof.json",dict(gpu=GPU,idle=idle,manifest=MANIFEST,cert=CERT,panel=PANEL,
          method="full causal FP32; dense vocabulary; no KV",files=files))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("parent","packs","cert","panel","wire","lib","out"):p.add_argument(n,type=Path)
    p.add_argument("--auth-curve",action="store_true")
    p.add_argument("hidden",nargs="+",type=Path);a=p.parse_args()
    with wsl.gpu_lock(GPU):replay(a)
