"""Disjoint calibration, blinded choices and scoring on real HQRA Mistral layer 2."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn.functional import linear,silu

from harpq import mixtral_wsl as wsl
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.qpredict import PINS, price, pca_rows, summarize
from qgroup_pages import LAYOUT
from qgroup_study import GPU, MANIFEST, CRC, boundary, name, rank, weights, write

MEM,COLD,K=price(4096,14336,32)
KEYS=("gate","moment","predict")


def dump(path,arrays):
    with path.open("xb") as f:
        for a in arrays:f.write(a.tobytes(order="C"))
    return sha256_file(path)


def read_model(root,pin):
    data=bound_bytes(root/"model.bin",pin,MEM)
    if len(data)!=MEM:raise ValueError("bad compact predictor length")
    shapes=[(32,4096),(14336,32),(14336,),(1,)]
    offset=0;out=[]
    for shape,dt in zip(shapes,("<f2","<f2","<f4","<f4"),strict=True):
        arr=np.frombuffer(data,dt,int(np.prod(shape)),offset).reshape(shape)
        if not np.isfinite(arr).all():raise ValueError("non-finite table")
        out.append(torch.from_numpy(arr.copy()).cuda());offset+=arr.nbytes
    if offset!=MEM or out[-1].item()<=0 or out[-2].min().item()<0:raise ValueError("invalid residual floor")
    return out


def project(w,v,b):
    z=linear(w.half(),v)
    mu=linear(z,b).float()
    rest=(w.square().sum(-1,keepdim=True)-z.float().square().sum(-1,keepdim=True)).clamp_min(0)
    return mu,rest


def fit(a,crc,x,layout):
    v=pca_rows(x.reshape(-1,4096).cpu().numpy(),32)
    up=weights(a.layout,layout["matrices"]["up"],"up",[2,3],crc)
    gate=weights(a.layout,layout["matrices"]["gate"],"gate",[2],crc)[2]
    tv=torch.from_numpy(v).cuda(); b=((up[3]-up[2])@tv.float().T).half().contiguous()
    noise,moment,energy=(torch.zeros(14336,dtype=torch.float64,device="cuda") for _ in range(3))
    rest_total=0.
    for w in x:
        g=silu(linear(w,gate))
        y4,y6=linear(w,up[2]),linear(w,up[3])
        diff=y6.double()-y4.double()
        mu,rest=project(w,tv,b)
        noise+=(diff-mu.double()).square().sum(0)
        moment+=diff.square().sum(0)
        energy+=((g*y6).double()-(g*y4).double()).square().sum(0)
        rest_total+=rest.double().sum().item()
    count=len(x)*64
    parts=(v,b.cpu().numpy(),(noise/count).float().cpu().numpy(),np.array([rest_total/count],"<f4"))
    if any(not np.isfinite(p).all() for p in parts) or sum(p.nbytes for p in parts)!=MEM:
        raise ValueError("invalid serialized fit")
    model=dump(a.out/"model.bin",parts)
    ctr=a.out/"controls.npz"
    with ctr.open("xb") as f:np.savez(f,moment=(moment/count).float().cpu().numpy(),
                                    static=rank(energy.reshape(-1,2).sum(1),K).cpu().numpy().astype("<u2"))
    return dict(model=model,controls=sha256_file(ctr),bytes=MEM)


def decisions(w,g,model,method,moment=None):
    signal=g.float().square()
    if method=="predict":
        v,b,noise,avg=model
        mu,rest=project(w,v,b)
        signal=signal*(mu.square()+noise*(rest/avg))
    elif method=="moment":signal=signal*moment
    elif method!="gate":raise ValueError("unknown causal method")
    return rank(signal.reshape(len(w),-1,2).sum(2),K)


def clock(w,g,model,moment):
    report={}
    for n in (1,64):
        methods={k:[] for k in KEYS}
        for i in range(4):
            for k in (KEYS if i%2==0 else KEYS[::-1]):
                def run(): return decisions(w[:n],g[:n],model,k,moment)
                for _ in range(4):run()
                torch.cuda.synchronize()
                st,en=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                wall=time.perf_counter_ns()
                st.record()
                for _ in range(20):run()
                en.record();en.synchronize()
                methods[k].append([st.elapsed_time(en)*1000/20,(time.perf_counter_ns()-wall)/20000])
        report[str(n)]=methods
    return report


def choices(a,crc,x,layout,fitrec):
    model=read_model(a.fit,fitrec["model"])
    with np.load(BytesIO(bound_bytes(a.fit/"controls.npz",fitrec["controls"],1<<17)),allow_pickle=False) as ctr:
        moment=torch.from_numpy(ctr["moment"]).cuda()
    gate=weights(a.layout,layout["matrices"]["gate"],"gate",[2],crc)[2]
    receipts={k:[] for k in KEYS}
    for w in x:
        g=silu(linear(w,gate))
        for k in KEYS:
            ix=decisions(w,g,model,k,moment)
            receipts[k].append(ix.cpu().numpy().astype("<u2"))
    hashes={k:dump(a.out/(k+".u16"),[np.stack(rows)]) for k,rows in receipts.items()}
    return dict(model=fitrec["model"],controls=fitrec["controls"],choices=hashes,
                selector_us=clock(w,g,model,moment),cold=COLD,warm=K)


def score(a,crc,x,layout,index,fitrec):
    rec=json.loads(bound_bytes(a.choices/"result.json",a.choice_pin,65536))
    if (rec["arm"]!=a.arm or rec["mode"]!="choose" or rec["model"]!=fitrec["model"] or
            rec["controls"]!=fitrec["controls"] or rec["panel"]!=PINS[a.arm]):
        raise ValueError("mismatched choices")
    chosen={}
    for k in KEYS:
        raw=bound_bytes(a.choices/(k+".u16"),rec["choices"][k],len(x)*64*K*2)
        ids=np.frombuffer(raw,"<u2").reshape(len(x),64,K)
        if np.max(ids)>=7168 or np.any(np.diff(np.sort(ids,axis=2),axis=2)==0):
            raise ValueError("invalid page plan")
        chosen[k]=ids
    with np.load(BytesIO(bound_bytes(a.fit/"controls.npz",fitrec["controls"],1<<17)),allow_pickle=False) as ctr:
        st=torch.from_numpy(ctr["static"].astype(np.int64)).cuda().expand(64,K)
    gate=weights(a.layout,layout["matrices"]["gate"],"gate",[2],crc)[2]
    up=weights(a.layout,layout["matrices"]["up"],"up",[2,3],crc)
    down=weights(a.packs,index[name("down")],"down",[3],crc)[3]
    order=np.frombuffer(bound_bytes(a.layout/"order.u16",layout["map"],28672),"<u2")
    inv=torch.from_numpy(np.argsort(order)).cuda()
    ledger={k:[] for k in (*KEYS,"cold","static","oracle")}
    for i,w in enumerate(x):
        g=silu(linear(w,gate));base=g*linear(w,up[2]);full=g*linear(w,up[3])
        e=(full.double()-base.double()).square().reshape(64,-1,2).sum(-1)
        def output(y):return linear(y.index_select(1,inv),down).double()
        target=output(full);den=(output(base)-target).square().sum().item()
        total=e.sum().item()
        ix={k:torch.from_numpy(rows[i].astype(np.int64)).cuda() for k,rows in chosen.items()}
        ix.update(static=st,cold=ix["predict"][:,:COLD],oracle=rank(e,K))
        for k,sel in ix.items():
            mask=torch.zeros_like(e,dtype=torch.bool).scatter_(1,sel,True).repeat_interleave(2,1)
            v=torch.where(mask,full,base)
            ledger[k].append([total,e.gather(1,sel).sum().item(),den,(output(v)-target).square().sum().item()])
    write(a.out/"ledger.json",ledger)
    return dict(grade=summarize(ledger),choices=a.choice_pin,ledger=sha256_file(a.out/"ledger.json"))


def main(a):
    count=32 if a.arm=="fit" else 64
    if (a.mode!="capture" and (a.mode=="fit")!=(a.arm=="fit")) or sha256_file(a.crc)!=CRC:
        raise ValueError("wrong calibration or heldout")
    crc=native_checksum(a.crc)
    index=json.loads(bound_bytes(a.packs/"manifest.json",MANIFEST,1<<20))["matrices"]
    with wsl.gpu_lock(GPU),torch.inference_mode():
        idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
        torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
        if a.mode=="capture":
            ids=np.load(BytesIO(bound_bytes(a.panel,PINS[a.arm],65536)),allow_pickle=False)
            if ids.shape!=(count,65) or ids.dtype!=np.int64:raise ValueError("wrong panel")
            x,ctx=boundary(a,index,crc,ids)
            with (a.out/"x.npy").open("xb") as f:np.save(f,x.cpu().numpy(),allow_pickle=False)
            body=dict(hidden=sha256_file(a.out/"x.npy"))
        else:
            layout=json.loads(bound_bytes(a.layout/"layout.json",LAYOUT,65536))
            cap=json.loads(bound_bytes(a.capture/"result.json",a.capture_pin,65536))
            if cap["mode"]!="capture" or cap["panel"]!=PINS[a.arm]:raise ValueError("wrong boundary")
            ctx=cap["ctx"]
            arr=np.load(BytesIO(bound_bytes(a.capture/"x.npy",cap["hidden"],count*64*4096*4+512)),allow_pickle=False)
            if arr.dtype!=np.float32 or arr.shape!=(count,64,4096) or not np.isfinite(arr).all():
                raise ValueError("wrong states")
            x=torch.from_numpy(arr).cuda()
        if a.mode=="fit":body=fit(a,crc,x,layout)
        elif a.mode in ("choose","score"):
            fitrec=json.loads(bound_bytes(a.fit/"result.json",a.fit_pin,65536))
            if fitrec["mode"]!="fit" or fitrec["panel"]!=PINS["fit"] or fitrec["layout"]!=LAYOUT:
                raise ValueError("wrong fit receipt")
            if a.mode=="choose":
                if (any((a.layout/(name("up")+"."+str(i))).exists() for i in range(4)) or
                        (a.packs/(name("up")+".2")).exists() or a.model.exists() or a.panel.exists()):
                    raise ValueError("causal worker can see target up")
                body=choices(a,crc,x,layout,fitrec)
            else:body=score(a,crc,x,layout,index,fitrec)
    write(a.out/"result.json",dict(**body,arm=a.arm,mode=a.mode,panel=PINS[a.arm],gpu=GPU,capture=a.capture_pin,
                                  idle=idle,ctx=ctx,layout=LAYOUT,physical_sparse=False))
    print(a.mode,a.arm,sha256_file(a.out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("capture","fit","choose","score"))
    p.add_argument("arm",choices=PINS)
    for k in ("model","packs","crc","panel","out","layout"):
        p.add_argument(k,type=Path)
    for k in ("fit","choices","capture"):p.add_argument("--"+k,type=Path)
    for k in ("fit-pin","choice-pin","capture-pin"):p.add_argument("--"+k)
    main(p.parse_args())
