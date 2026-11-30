"""Calibrate a detached catalog, select pages blind, and grade the same Mistral block."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear,silu

from harpq import mixtral_wsl as wsl
from harpq.anchor_packets import frame,read_matrix
from harpq.qleaf import build_table, costs, PINS, grade
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from qgroup_pages import LAYOUT
from qgroup_study import GPU,MANIFEST,CRC,boundary,weights,name,rank,write
from qpredict_study import dump

SIZE,COLD,K=costs(14336)
ARMS=("warm","cold","inline","static","oracle")


def stage1(parts,row,crc):
    parent=bytes(32)
    for stage,body in enumerate(parts[:2]):
        parent=sha256(frame(name("up"),row,4096,stage,parent,body,crc)).digest()
    return parent


def package(a,layout,crc):
    parents=[];pages=[]
    for row,bodies,n in read_matrix(a.layout,name("up"),layout["matrices"]["up"],3,crc):
        if len(bodies)!=3:raise ValueError("missing source refinement")
        parents.append(stage1(bodies,row,crc))
        pages.extend(bodies[2][j:j+4096] for j in range(0,len(bodies[2]),4096))
    table=build_table(name("up"),LAYOUT,parents,pages,crc)
    with (a.out/"catalog.bin").open("xb") as f:f.write(table)
    with (a.out/"pages.bin").open("xb") as f:
        for body in pages:f.write(body)
    return dict(catalog=sha256(table).hexdigest(),bytes=len(table),page_file=sha256_file(a.out/"pages.bin"))


def fit(a,x,layout,crc):
    pkg=package(a,layout,crc)
    gate=weights(a.layout,layout["matrices"]["gate"],"gate",[2],crc)[2]
    up=weights(a.layout,layout["matrices"]["up"],"up",[2,3],crc)
    energy=torch.zeros(3584,device="cuda",dtype=torch.float64)
    for w in x:
        g=silu(linear(w,gate));b=g*linear(w,up[2]);f=g*linear(w,up[3])
        energy+=(f.double()-b.double()).square().reshape(64,3584,4).sum((0,2))
    return dict(**pkg,static=rank(energy,K).tolist())


def choose(a,x,layout,crc):
    if a.model.exists() or (a.layout/(name("up")+".2")).exists() or (a.fit/"pages.bin").exists():
        raise ValueError("target-visible chooser")
    gate=weights(a.layout,layout["matrices"]["gate"],"gate",[2],crc)[2]
    ids={2:[],4:[]}
    for w in x:
        g=silu(linear(w,gate)).double().square()
        for width in ids:
            ix=rank(g.reshape(64,-1,width).sum(2),K)
            ids[width].append(ix.cpu().numpy().astype("<u2"))
    return dict(plans={str(n):dump(a.out/f"w{n}.u16",seq) for n,seq in ids.items()})


def get_plan(a,width,receipt):
    buf=bound_bytes(a.choices/f"w{width}.u16",receipt["plans"][str(width)],64*64*K*2)
    ix=np.frombuffer(buf,"<u2").reshape(64,64,K)
    if ix.max()>=14336//width or np.any(np.diff(np.sort(ix,axis=2),axis=2)==0):
        raise ValueError("impossible choices")
    return ix


def score(a,x,layout,index,crc,cal,ch):
    choices={width:get_plan(a,width,ch) for width in (2,4)}
    gate=weights(a.layout,layout["matrices"]["gate"],"gate",[2],crc)[2]
    up=weights(a.layout,layout["matrices"]["up"],"up",[2,3],crc)
    down=weights(a.packs,index[name("down")],"down",[3],crc)[3]
    order=np.frombuffer(bound_bytes(a.layout/"order.u16",layout["map"],28672),"<u2")
    inv=torch.from_numpy(np.argsort(order)).cuda()
    refs=[];rows={n:[] for n in ARMS}
    for i,w in enumerate(x):
        g=silu(linear(w,gate));base=g*linear(w,up[2]);full=g*linear(w,up[3])
        e=(full.double()-base.double()).square();den=e.sum().item()
        def project(y):return linear(y.index_select(1,inv),down)
        target=project(full).double();post=(project(base).double()-target).square().sum().item()
        new,inline=(torch.from_numpy(choices[n][i].astype(np.int64)).cuda() for n in (4,2))
        masks=dict(warm=new,cold=new[:,:COLD],inline=inline,
                   static=torch.tensor(cal["static"],device="cuda").expand(64,K),
                   oracle=rank(e.reshape(64,-1,4).sum(2),K))
        for n,ix in masks.items():
            width=2 if n=="inline" else 4
            err=e.reshape(64,-1,width).sum(2)
            mask=torch.zeros_like(err,dtype=torch.bool).scatter_(1,ix,True).repeat_interleave(width,1)
            y=project(torch.where(mask,full,base));rem=(y.double()-target).square().sum().item()
            rows[n].append([den,err.gather(1,ix).sum().item(),post,rem])
            if n=="warm" and i%8==0:refs.append(y[-1].cpu().numpy())
    write(a.out/"ledger.json",rows)
    return dict(grade=grade(rows),ledger=sha256_file(a.out/"ledger.json"),reference=dump(a.out/"witness.f32",refs))


def main(a):
    if sha256_file(a.crc)!=CRC:raise ValueError("wrong CRC library")
    crc=native_checksum(a.crc)
    index=json.loads(bound_bytes(a.packs/"manifest.json",MANIFEST,1<<20))["matrices"]
    with torch.inference_mode(),wsl.gpu_lock(GPU):
        idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
        torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
        if a.mode=="capture":
            ids=np.load(BytesIO(bound_bytes(a.panel,PINS[a.arm],65536)),allow_pickle=False)
            if ids.shape!=((32 if a.arm=="fit" else 64),65):raise ValueError("panel geometry")
            x,ctx=boundary(a,index,crc,ids)
            with (a.out/"x.npy").open("xb") as f:np.save(f,x.cpu().numpy(),allow_pickle=False)
            data=dict(hidden=sha256_file(a.out/"x.npy"))
        else:
            layout=json.loads(bound_bytes(a.layout/"layout.json",LAYOUT,65536))
            cap=json.loads(bound_bytes(a.capture/"result.json",a.capture_pin,65536))
            if cap["mode"]!="capture" or cap["panel"]!=PINS[a.arm]:raise ValueError("wrong capture")
            arr=np.load(BytesIO(bound_bytes(a.capture/"x.npy",cap["hidden"],(65<<20))),allow_pickle=False)
            x=torch.from_numpy(arr).cuda();ctx=cap["ctx"]
            if a.mode=="fit":data=fit(a,x,layout,crc)
            elif a.mode=="choose":data=choose(a,x,layout,crc)
            else:
                cal=json.loads(bound_bytes(a.fit/"result.json",a.fit_pin,65536))
                ch=json.loads(bound_bytes(a.choices/"result.json",a.choice_pin,65536))
                if cal["panel"]!=PINS["fit"] or ch["panel"]!=PINS[a.arm] or ch["capture"]!=a.capture_pin:
                    raise ValueError("wrong frozen inputs")
                if a.mode=="score":data=score(a,x,layout,index,crc,cal,ch)
                else:
                    from qleaf_read import run
                    data=run(a,x,layout,index,crc,cal,ch)
    write(a.out/"result.json",dict(**data,arm=a.arm,mode=a.mode,panel=PINS[a.arm],gpu=GPU,idle=idle,
                                  layout=LAYOUT,ctx=ctx,capture=a.capture_pin,fit=a.fit_pin,choices=a.choice_pin))
    print(a.mode,a.arm,sha256_file(a.out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("capture","fit","choose","score","read"))
    p.add_argument("arm",choices=PINS)
    for k in ("model","packs","crc","panel","out","layout","fit","capture","choices"):p.add_argument(k,type=Path)
    for k in ("fit-pin","choice-pin","capture-pin"):p.add_argument("--"+k)
    main(p.parse_args())
