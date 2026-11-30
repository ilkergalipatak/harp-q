"""Diagnostic only: compare the sealed common histories to the original weights, not to own rollouts."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_anchor_wire import read_score_rows
from audit_k_tail import bounded,npfile,need,verify_admission,GPU,sha256_file
from harpq.k_requests import PANEL
from harpq.lazy_experts import bound_bytes
from harpq.mistral_quality import token_losses
from harpq.mistral_spec import SHARDS

PRIMARY="ae3b4d290e14b6414c020fc2064573cd4ae393b5feda1a24a77dea72ef85dde1"


def audit(root):
    prior=bounded(root/"audit.json",PRIMARY)
    ids=npfile(root/"panel/ids.npy",PANEL)
    d=root/"original"; r=json.loads((d/"run.json").read_bytes())
    verify_admission(GPU,r["idle"])
    need((r["gpu"],r["panel"],r["inputs"],r["calls"],r["weights_buffer_bytes"],r["shards"])==
         (GPU,PANEL,ids[:,:23].tolist(),224,4096*14336*4,{n:list(v) for n,v in SHARDS.items()}),"wrong oracle")
    f=BytesIO(bound_bytes(d/"scores.npy",r["scores"],(4*8*32000*4)+4096))
    original=np.load(f,allow_pickle=False)
    need(original.shape==(4,8,32000) and original.dtype==np.float32 and not f.read(1)
         and np.isfinite(original).all(),"bad full-precision scores")
    panel={};changes=[]
    for i in range(4):
        key=f"r{i}-common"
        req=prior["requests"][key]
        pp=root/"out"/f"{key}-2-ahead"; qp=root/"external"/key
        ex=bounded(qp/"run.json",req["external"])
        outputs=[read_score_rows(pp/"scores.npy",prior["cases"][pp.name]["scores"],32),
                 read_score_rows(qp/"scores.npy",ex["scores"],32),original[i]]
        need(all(y.shape==(8,32000) for y in outputs),"different common horizon")
        preds=[y.argmax(1) for y in outputs]
        gold=ids[i,16:24]
        nll=[float(token_losses(y[None],gold[None]).mean()) for y in outputs]
        need(nll[:2]==req["nll"],"different NLL histories")
        panel[i]=dict(nll=nll,original_picks=preds[-1].tolist(),
                      top1_vs_original=[int((p==preds[-1]).sum()) for p in preds[:2]],
                      correct_vs_text=[int((p==gold).sum()) for p in preds])
        for pos in np.flatnonzero(preds[0]!=preds[1]):
            y=original[i,pos]
            a,b=int(preds[0][pos]),int(preds[1][pos])
            changes.append(dict(row=i,selection=int(pos)+1,packet=a,q4=b,original=int(y.argmax()),gold=int(gold[pos]),
                                original_rank=[int((y>y[t]).sum())+1 for t in (a,b)],
                                original_packet_minus_q4=float(y[a])-float(y[b])))
    return dict(primary=PRIMARY,raw=sha256_file(d/"run.json"),scores=r["scores"],windows=panel,
                differences=changes,speed=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,allow_nan=False))
