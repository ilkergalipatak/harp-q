"""S2 offline numerical screen and independent width-one expectations; not a serving process."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from harpq.granite_headroom import bf16_values
from harpq.granite_progressive import name_for
from harpq.granite_rtn_anchor import Stage, _digest, decode
from harpq.granite_rtn_wire import frame_size, unframe
from harpq.granite_stripe_route import pick
from harpq.integrity import sha256_file
from granite_rtn_stream import MANIFEST

RECEIPTS=("94d6f629be3290959acc779b0b5c47e50728ddbcf52c6a546efb15f9ab9e8cca",
          "c816d4bf1f5b17b435480b2ee852ed53fbb7f4c219d0ed788189ddc33c544914")
SIDES=(("input",1024),("output",512))


def need(ok,reason):
    if not ok:raise ValueError(reason)


def dump(path,data):
    with path.open("x") as f:json.dump(data,f,sort_keys=True,allow_nan=False)


def digest(t):
    return sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def gpu_words(a):
    return torch.from_numpy(np.asarray(a).copy()).view(torch.bfloat16).cuda()


def expert(x,weights):
    a,b=F.linear(x,weights[0]).chunk(2,-1)
    return F.linear(F.silu(a)*b,weights[1])


def setup():
    need(os.environ.get("CUDA_VISIBLE_DEVICES")=="0" and torch.cuda.device_count()==1 and
         "RTX 4090" in torch.cuda.get_device_name(0),"single physical 4090 required")
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False


def banks(root,out):
    bank=root/"rtn-wire-v1"
    need(sha256_file(bank/"manifest.json")==MANIFEST,"wrong stage bank")
    meta=json.loads((bank/"manifest.json").read_bytes())["matrices"]
    pins=bytearray();choices=bytearray();weights=[];scanned=0
    for e in range(32):
        by_side=[]
        for side,(part,cols) in enumerate(SIDES):
            name=name_for(0,e,part); chains=[[] for _ in range(8)]; hashes=[[] for _ in range(8)]
            for s in range(4):
                raw=(bank/"pack"/f"{name}.{s}").read_bytes();f=frame_size(cols,s)
                need(len(raw)==8*f and sha256(raw).hexdigest()==meta[name]["sha"][s],"bad source stage")
                scanned+=len(raw)
                for r,chain in enumerate(chains):
                    blob=raw[r*f:(r+1)*f]; body=unframe(blob,name,128*r,cols,s,hashes[r][-1] if s else bytes(32))
                    hashes[r].append(sha256(blob).digest())
                    parent=chain[-1].digest if chain else bytes(32)
                    chain.append(Stage(s,parent,body,_digest(cols,s,parent,body)))
            pins.extend(b"".join(h for row in hashes for h in row))
            lo,hi=[torch.from_numpy(np.concatenate([decode(c[:d],cols) for c in chains])).bfloat16().cuda()
                   for d in (3,4)]
            energy=(hi.double()-lo.double()).square().reshape(8,-1).sum(1).cpu().numpy()
            choice=pick(energy,side); choices.append(sum(1<<r for r in choice))
            mixed=lo.clone()
            for r in choice:mixed[128*r:128*(r+1)]=hi[128*r:128*(r+1)]
            by_side.append((lo,hi,mixed))
        weights.append(list(zip(*by_side,strict=True)))
    need(len(pins)==65536 and len(choices)==64,"index size")
    for name,data in (("index.bin",pins),("choices.bin",choices)):
        with (out/name).open("xb") as f:f.write(data)
    return weights,scanned


def kind(arm,rank):
    if arm=="B" and rank<2:return 1
    if arm=="C" and rank<4:return 2
    return 0


@torch.inference_mode()
def screen(root,out):
    setup();weights,scanned=banks(root,out); panels={};points=[];expected=[]
    for label,pin in zip("AB",RECEIPTS,strict=True):
        old=root/"refine-headroom.BTtTiL"/label
        need(sha256_file(old/"receipt.json")==pin,"untrusted capture")
        rec=json.loads((old/"receipt.json").read_bytes());need(rec["pack"]==MANIFEST,"wrong capture bank")
        windows=[]
        for j in range(8):
            meta=old/f"input-{j}.npz"; raw=old/f"expert-{j}.npy"
            for path in (meta,raw):need(sha256_file(path)==rec["files"][path.name],"capture file changed")
            with np.load(meta,allow_pickle=False) as z:ids,g,x=(z[k][0] for k in ("ids","gate","x"))
            need(ids.shape==(64,8) and np.all(np.diff(np.sort(ids.astype(int),1),axis=1)>0)
                 and ids.max()<32 and g.shape==(64,8) and x.shape==(64,1024),"capture geometry")
            ref=np.load(raw,mmap_mode="r",allow_pickle=False)[0]
            need(ref.shape==(3,64,8,1024),"missing BF16 endpoints")
            xx=gpu_words(x);candidate=np.empty_like(ref[0]);endpoints=0
            for e in range(32):
                t,r=np.nonzero(ids==e)
                if len(t)==0:continue
                inp=xx[torch.as_tensor(t,device="cuda")]
                for k in range(3):
                    got=expert(inp,weights[e][k]).view(torch.int16).cpu().numpy().view("<u2")
                    if k<2:
                        need(np.array_equal(got,ref[k+1,t,r]),f"endpoint divergence {label}/{j}/{e}/{k}")
                        endpoints+=len(t)
                    else:candidate[t,r]=got
            need(endpoints==1024,"incomplete endpoint check")
            gates=bf16_values(g).astype("f8")[:,:,None]
            truth=bf16_values(ref[0]).astype("f8")
            row={}
            for arm,d in (("A",ref[1]),("B",np.concatenate((ref[2,:,:2],ref[1,:,2:]),1)),
                          ("C",np.concatenate((candidate[:,:4],ref[1,:,4:]),1))):
                delta=bf16_values(d).astype("f8")-truth
                row[arm]=float(np.square((delta*gates).sum(1)).sum())
            windows.append(row)
            if j==0:
                for t in (32,63):
                    points.append(dict(panel=label,t=t,ids=ids[t].tolist(),g=g[t].tolist(),x=x[t].tolist()))
                    scores={}
                    for arm in "ABC":
                        outs=[expert(xx[t:t+1],weights[e][kind(arm,r)]) for r,e in enumerate(ids[t])]
                        gate=gpu_words(g[t])
                        scores[arm]=digest((torch.cat(outs).double()*gate.double()[:,None]).sum(0))
                    expected.append(scores)
        total={k:sum(w[k] for w in windows) for k in "ABC"}
        panels[label]=dict(windows=windows,total=total,delta=1-total["C"]/total["B"],
                           wins=sum(w["C"]<w["B"] for w in windows))
    dump(out/"points.json",points)
    return dict(panels=panels,offline_file_bytes=scanned,endpoint_expert_rows=16*1024,
                passes=all(v["delta"]>=.05 and v["wins"]>=6 for v in panels.values()),expected=expected,
                pins={n:sha256_file(out/n) for n in ("points.json","index.bin","choices.bin")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    dump(a.out/"screen.json",screen(a.root,a.out))
