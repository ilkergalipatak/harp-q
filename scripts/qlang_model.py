"""GPU 0, streamed 224-projection quality witness. No throughput inference."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear,silu
from harpq import mixtral_wsl as wsl
from harpq.anchor_packets import read_matrix,decode_stripe
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.mistral_quality import token_losses
from harpq.mistral_spec import names,SHARDS
from harpq.qgroup import channel_order
from harpq.qlang import ARMS,PINS,depth,diagnostic_depth,static_plan,layout
from qgroup_study import MANIFEST,GPU,CRC,rank,write
from score_mistral_anchor import PacketLinear,attach_model

REFERENCE="9864b54872a105f73da75e7fa7326394349ddc8aecf2bad37b08fa778e3b5e75"
K=924


class Engine:
    def __init__(self,packs,index,crc,precision=depth):
        self.packs,self.index,self.crc=packs,index,crc
        self.precision=precision
        self.shifts=torch.tensor([0,2,4,6],dtype=torch.uint8,device="cuda")
        self.maps={};self.reset()

    def reset(self):
        self.read=0;self.selections={};self.gate=None

    def apply(self,n,x,levels):
        m=self.index[n];r,c=m["shape"]
        ws={d:torch.empty((r,c),device="cuda") for d in levels}
        for row,parts,cost in read_matrix(self.packs,n,m,max(levels),self.crc):
            if len(parts)!=max(levels):raise ValueError("refinement absent")
            self.read+=cost
            for d,w in ws.items():
                t=PacketLinear.expand(self,parts[:d],c)
                if row==0 and not np.array_equal(t.cpu().numpy(),decode_stripe(parts[:d],c)):
                    raise ValueError("GPU stripe differs from NumPy")
                w[row:row+128].copy_(t)
        return {d:linear(x,w) for d,w in ws.items()}

    def fit(self,i,g,ys):
        if i in self.maps or len(g)!=32:raise ValueError("training scope")
        sig=[];e=torch.zeros(14336,dtype=torch.float64,device="cuda")
        for j,w in enumerate(g):
            top=rank(w.abs(),3584)
            flags=torch.zeros_like(w,dtype=torch.uint8).scatter_(1,top,1)
            sig.append(flags.reshape(4,16,-1).sum(1,dtype=torch.uint8).cpu().numpy())
            err=(w*ys[3][j]).double()-(w*ys[2][j]).double()
            e+=err.square().sum(0)
        p=channel_order(np.concatenate(sig).T)
        self.maps[i]=(p,static_plan(e.cpu().numpy(),p,K))

    def select(self,i,g,arm,k=K):
        p,s=self.maps[i]
        inv=torch.from_numpy(np.argsort(p)).cuda();perm=torch.from_numpy(p.astype("int64")).cuda()
        chunks=[]
        # The decision uses only W4 gate activations, before opening this up residual.
        for w in g:
            if arm=="dynamic":
                idx=rank(w.double().square().index_select(-1,perm).reshape(len(w),3584,4).sum(-1),k)
            else:idx=torch.from_numpy(s[:k].astype("int64")).cuda().expand(len(w),-1)
            chunks.append(idx)
        ids=torch.stack(chunks);raw=ids.cpu().numpy().astype("<u2")
        self.selections[i]=dict(pages=raw.size,hash=sha256(raw.tobytes()).hexdigest())
        return (torch.zeros((*g.shape[:-1],3584),device="cuda",dtype=torch.bool)
                .scatter_(-1,ids,True).repeat_interleave(4,dim=-1).index_select(-1,inv))

    def linear(self,n,x,arm):
        d=self.precision(n,arm);i=int(n.split(".")[2])
        if n.endswith(".up_proj") and arm in ("fit","dynamic","static"):
            if self.gate is None or self.gate[0]!=i:raise ValueError("gate/up order")
            _,g=self.gate;self.gate=None
            mask=self.select(i,g,arm) if arm!="fit" else None
            y=self.apply(n,x,(2,3))
            if arm=="fit":
                self.fit(i,g,y);return y[3]
            return torch.where(mask,y[3],y[2])
        if self.gate is not None:raise ValueError("uncleared gate")
        y=self.apply(n,x,(d,))[d]
        if n.endswith(".gate_proj") and arm in ("fit","dynamic","static"):self.gate=(i,silu(y))
        return y


def restore(e,fit):
    r=json.loads((fit/"result.json").read_bytes())
    if r["panel"]!=PINS["fit"] or r["manifest"]!=MANIFEST or r["job"]!="fit":raise ValueError("unbound training")
    if sha256_file(fit/"maps.npz")!=r["maps"]:raise ValueError("map hash")
    with np.load(fit/"maps.npz",allow_pickle=False) as z:
        ps,ss=z["p"],z["s"]
    if ps.shape!=(32,14336) or ss.shape!=(32,K):raise ValueError("map geometry")
    for p,s in zip(ps,ss):layout(p,s,14336,K)
    e.maps=dict(enumerate(zip(ps,ss)))
    return r["maps"]


def score_windows(logits,ids,*,per_target=False):
    window=[]
    for j in range(0,len(ids),2):
        z=logits[j:j+2];labels=ids[j:j+2,1:]
        losses=token_losses(z.cpu().numpy(),labels)
        use=z.double();ix=torch.from_numpy(labels.copy()).cuda().unsqueeze(-1)
        gpu=(use.logsumexp(-1)-use.gather(-1,ix).squeeze(-1)).cpu().numpy()
        if not np.allclose(gpu,losses,rtol=0,atol=1e-10):raise ValueError("FP64 scorer")
        window.extend((losses if per_target else losses.mean(1)).tolist())
    return window


@torch.inference_mode()
def run(a):
    idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    diag=a.job.startswith("diag-");panel=a.job.removeprefix("diag-")
    if sha256_file(a.panel)!=PINS[panel] or sha256_file(a.crc)!=CRC:raise ValueError("wrong input")
    ids=np.load(a.panel,allow_pickle=False);batch=32 if a.job=="fit" else 64
    if ids.dtype!=np.int64 or ids.shape!=(batch,65):raise ValueError("shape")
    meta=json.loads(bound_bytes(a.packs/"manifest.json",MANIFEST,1<<20));index=meta["matrices"]
    if meta["format"]!="HQRA0001" or set(index)!=names(True)[0] or meta["shards"]!={k:list(v) for k,v in SHARDS.items()}:
        raise ValueError("manifest provenance")
    precision=diagnostic_depth if diag else depth
    e=Engine(a.packs,index,native_checksum(a.crc),precision)
    net,state,order,shared,dev=attach_model(a.model,index,e)
    result=dict(job=a.job,panel=PINS[panel],gpu=GPU,idle=idle,manifest=MANIFEST,
                shared_bytes=shared,shared_gpu_bytes=dev,arms={})
    factors=("control","gate","down","both")
    arms={"replay":["w8"],"fit":["fit"],"wiki":ARMS,"play":ARMS[::-1],
          "diag-wiki":factors,"diag-play":factors[::-1]}[a.job]
    if a.job in ("wiki","play"):result["maps"]=restore(e,a.fit)
    for arm in arms:
        state.prefix=arm;state.names.clear();e.reset()
        y=net(input_ids=torch.from_numpy(ids[:,:64].copy()).cuda(),use_cache=False)
        expected=sum(sum(index[n]["size"][:precision(n,arm)]) for n in order)
        if (state.names!=order or e.read!=expected or y.logits.shape!=(batch,64,32000)
                or y.past_key_values is not None or e.gate is not None):raise ValueError("incomplete graph/bill")
        window=score_windows(y.logits,ids);del y
        if arm in ("dynamic","static") and (set(e.selections)!=set(range(32)) or
                any(v["pages"]!=batch*64*K for v in e.selections.values())):raise ValueError("selection bill")
        if arm=="fit":
            if set(e.maps)!=set(range(32)):raise ValueError("fit incomplete")
            with (a.out/"maps.npz").open("xb") as f:
                np.savez_compressed(f,p=np.stack([e.maps[i][0] for i in range(32)]),s=np.stack([e.maps[i][1] for i in range(32)]))
            result["maps"]=sha256_file(a.out/"maps.npz")
        if arm=="w8":
            old=json.loads(bound_bytes(a.ref,REFERENCE,1<<20))
            result["max_window_error"]=float(np.max(np.abs(np.asarray(window)-old["windows"])))
            if result["max_window_error"]>1e-5:raise ValueError("W8 replay differs")
        result["arms"][arm]=dict(windows=window,nll=float(np.mean(window)),actual_file_bytes=e.read,
            selections=e.selections,calls=len(order))
        print("completed",arm,float(np.mean(window)),flush=True)
    write(a.out/"result.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("job",choices=("fit","replay","wiki","play","diag-wiki","diag-play"))
    for k in ("panel","model","packs","crc","ref","fit","out"):p.add_argument(k,type=Path)
    with wsl.gpu_lock(GPU):run(p.parse_args())
