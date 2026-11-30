"""Block-2 HQRA up-projection mechanism screen, not model NLL, latency or sparse I/O."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from harpq.integrity import sha256_file
from harpq.anchor_packets import decode_stripe, frame_size, read_matrix
from harpq.lazy_experts import bound_bytes
from k_ffn_graph_bench import PINS

MANIFEST="a1a345721964d54fface132e65e414224b8bc2cf2364a0a55b01e7d3ab9ddd44"
GPU="GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
POLICIES=("causal","static","stride","oracle")


def top(score,k):
    if score.ndim!=2 or not 0<k<=score.shape[1] or not np.isfinite(score).all():
        raise ValueError("invalid stripe scores or budget")
    mask=np.zeros(score.shape,dtype=bool)
    np.put_along_axis(mask,np.argsort(-score,axis=1,kind="stable")[:,:k],True,axis=1)
    return mask


def masks(signal,error,k,half):
    if signal.shape!=error.shape or len(signal)!=2*half or error.shape[1]%k or np.any(error<0):
        raise ValueError("invalid disjoint histories")
    static=np.repeat(np.stack((error[half:].mean(0),error[:half].mean(0))),half,axis=0)
    stride=np.zeros(signal.shape,dtype=bool);stride[:,::signal.shape[1]//k]=True
    return dict(causal=top(signal,k),static=top(static,k),stride=stride,oracle=top(error,k))


def grade(arr):
    signal,err=arr["signal"],arr["error"]
    if (signal.shape!=(14,112) or err.shape!=signal.shape or not np.isfinite(err).all() or np.min(err)<0 or
            arr["frozen"].dtype!=np.bool_ or not np.array_equal(arr["frozen"],top(signal,28))):
        raise ValueError("changed causal choices or incomplete histories")
    choice=masks(signal,err,28,7)
    def output_loss(key,ix):
        a,b=arr[key],arr["full"]
        if a.shape!=b.shape or a.shape!=(14,4096) or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("incomplete FFN boundary")
        return np.square(a[ix].astype("f8")-b[ix]).sum()
    reports={}
    for h,ix in zip(PINS,(slice(0,7),slice(7,14)),strict=True):
        base=output_loss("base",ix); total=err[ix].sum()
        if min(base,total)<=0:raise ValueError("no measurable refinement")
        inner={k:float((err[ix]*v[ix]).sum()/total) for k,v in choice.items()}
        out={k:float(1-output_loss(k,ix)/base) for k in choice}
        if max(inner.values())>inner["oracle"]+1e-12:raise ValueError("invalid hidden oracle")
        # Prespecified mechanism requirements on each history, not a language-quality gate.
        reports[h]=dict(hidden=inner,down=out,
                        passed=bool(inner["causal"]>=.5 and inner["causal"]-inner["static"]>=.10 and
                                    out["causal"]>=.30 and out["causal"]>out["static"]))
    return reports


def replay(root,pin):
    from harpq.mixtral_wsl import verify_admission
    rec=json.loads(bound_bytes(root/"result.json",pin,1<<16));d=root/"tmp/gate"
    if rec["manifest"]!=MANIFEST or rec["inputs"]!=PINS or rec["gpu"]!=GPU or rec["physical_sparse_run"] is not False:
        raise ValueError("different quality screen")
    verify_admission(GPU,rec["idle"])
    depths=(("gate",2,14336,4096),("up",3,14336,4096),("down",3,4096,14336))
    if rec["seen"]!={k:r//128*sum(frame_size(c,s) for s in range(n)) for k,n,r,c in depths}:
        raise ValueError("incomplete dense oracle")
    choices=json.loads(bound_bytes(d/"choices.json",rec["choices"],1<<16))
    with np.load(BytesIO(bound_bytes(d/"raw.npz",rec["raw"],3<<20)),allow_pickle=False) as data:
        v=grade(data)
        expected=[np.flatnonzero(row).tolist() for row in top(data["signal"],28)]
    if (choices!=dict(names=["gate"],pins=PINS,chosen=expected) or v!=rec["grade"] or
            rec["per_refinement_frame"]!=frame_size(4096,2)):
        raise ValueError("different pre-up receipt or scores")
    return dict(result=pin,grade=v,frame=frame_size(4096,2),oracle_bytes=sum(rec["seen"].values()))


def run(a):
    import torch
    from harpq import mixtral_wsl as wsl
    from harpq.mistral_packing import native_checksum
    from screen_k_attest import CRC
    wsl.verify_cuda_mask(GPU)
    if sha256_file(a.crc)!=CRC:raise ValueError("different CRC32C library")
    crc=native_checksum(a.crc)
    index=json.loads(bound_bytes(a.packs/"manifest.json",MANIFEST,1<<20))["matrices"]
    seen={}; folder=a.out
    folder.mkdir(mode=0o700,exist_ok=False)
    with wsl.gpu_lock(GPU), torch.inference_mode():
        idle=wsl.check_idle(GPU)
        torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
        xs=[]
        for h,pin in PINS.items():
            with np.load(BytesIO(bound_bytes(a.capture/"out"/("capture-"+h)/"packet/block2.npz",pin,2<<20)),
                         allow_pickle=False) as f:xs.append(f["x"])
        x=torch.from_numpy(np.concatenate(xs)).cuda()
        if x.shape!=(14,4096) or x.dtype!=torch.float32:raise ValueError("unexpected captured states")
        def load(role,depths):
            name="model.layers.2.mlp."+role+"_proj";m=index[name];r,c=m["shape"]
            weights={d:torch.empty((r,c),device="cuda") for d in depths};bill=0
            for row,payload,n in read_matrix(a.packs,name,m,max(depths),crc):
                if len(payload)!=max(depths):raise ValueError("incomplete oracle prefix")
                for d,w in weights.items():w[row:row+128].copy_(torch.from_numpy(decode_stripe(payload[:d],c)))
                bill+=n
            if bill!=sum(m["size"][:max(depths)]):raise ValueError("incomplete stage reads")
            seen[role]=bill
            return weights
        linear=torch.nn.functional.linear
        gate=torch.nn.functional.silu(linear(x,load("gate",[2])[2]))
        signal=gate.cpu().numpy().astype("f8").reshape(14,112,128)
        signal=np.square(signal).sum(2);frozen=top(signal,28)
        # No up or down file has been opened when this receipt is written.
        with (folder/"choices.json").open("x") as f:
            json.dump(dict(names=list(seen),pins=PINS,chosen=[np.flatnonzero(v).tolist() for v in frozen]),f)
        ws=load("up",[2,3])
        base,full=(gate*linear(x,ws[d]) for d in (2,3));del ws
        err=np.square(full.cpu().numpy().astype("f8")-base.cpu().numpy().astype("f8")).reshape(14,112,128).sum(2)
        choices=masks(signal,err,28,7)
        if not np.array_equal(choices["causal"],frozen):raise ValueError("policy changed after oracle")
        down=load("down",[3])[3]
        arr=dict(signal=signal,error=err,frozen=frozen,base=linear(base,down).cpu().numpy(),
                 full=linear(full,down).cpu().numpy())
        for key,mask in choices.items():
            select=torch.from_numpy(mask.repeat(128,axis=1)).cuda()
            arr[key]=linear(torch.where(select,full,base),down).cpu().numpy()
    with (folder/"raw.npz").open("xb") as f:np.savez(f,**arr)
    return dict(grade=grade(arr),raw=sha256_file(folder/"raw.npz"),choices=sha256_file(folder/"choices.json"),
                manifest=MANIFEST,inputs=PINS,seen=seen,per_refinement_frame=frame_size(4096,2),
                idle=idle,physical_sparse_run=False,gpu=GPU)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="operation",required=True);measure=sub.add_parser("measure");audit=sub.add_parser("audit")
    for k in ("packs","capture","crc","out"):measure.add_argument(k,type=Path)
    audit.add_argument("root",type=Path);audit.add_argument("pin")
    a=p.parse_args();val=run(a) if a.operation=="measure" else replay(a.root,a.pin)
    print(json.dumps(val,sort_keys=True,allow_nan=False))
