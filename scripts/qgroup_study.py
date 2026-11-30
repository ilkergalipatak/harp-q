"""Fit or independently score a fixed channel layout on one sealed panel."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear, silu

from harpq import mixtral_wsl as wsl
from harpq.anchor_packets import frame, read_matrix, decode_stripe
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.qgroup import PINS, channel_order, reorder_chunks, gains
from q_gate_stripes import GPU, MANIFEST
from score_mistral_anchor import PacketLinear, attach_model
from screen_k_attest import CRC

def write(path,value):
    with path.open("x") as f:
        json.dump(value,f,sort_keys=True,allow_nan=False)


def name(role):
    return "model.layers.2.mlp."+role+"_proj"


def boundary(a,index,crc,ids):
    engine=PacketLinear(a.packs,index,crc)
    net,state,order,_,_=attach_model(a.model,index,engine)
    state.prefix="2"
    engine.read=engine.payload=engine.proof_d2h=0
    capture=[]
    class Stop(Exception):
        pass
    def pre(module,args):
        capture.append(args[0].detach())
        raise Stop()
    with net.model.layers[2].mlp.register_forward_pre_hook(pre):
        try:
            net.model(input_ids=torch.from_numpy(ids[:,:64].copy()).cuda(),use_cache=False)
        except Stop:
            pass
    exp=sum(sum(index[n]["size"][:2]) for n in order[:18])
    if (state.names!=order[:18] or len(capture)!=1 or capture[0].shape!=(len(ids),64,4096)
            or engine.read!=exp):
        raise ValueError("not the first 18 exact W4 projections")
    return capture[0],dict(bytes=exp,projections=state.names)


def weights(root,m,role,depths,crc):
    r,c=m["shape"]; out={d:torch.empty((r,c),device="cuda") for d in depths}
    seen=0
    for row,bodies,n in read_matrix(root,name(role),m,max(depths),crc):
        if len(bodies)!=max(depths):
            raise ValueError("incomplete quality witness")
        for d,w in out.items():
            w[row:row+128].copy_(torch.from_numpy(decode_stripe(bodies[:d],c)))
        seen+=n
    if seen!=sum(m["size"][:max(depths)]):
        raise ValueError("matrix accounting")
    return out


def repack(root,out,role,m,p,crc):
    src=[parts for row,parts,n in read_matrix(root,name(role),m,4,crc)]
    if any(len(b)!=4 for b in src):
        raise ValueError("incomplete repack source")
    r,c=m["shape"]
    new=reorder_chunks(src,c,p)
    if reorder_chunks(new,c,np.argsort(p))!=src:
        raise ValueError("row payload inverse failed")
    files=[out/(name(role)+"."+str(i)) for i in range(4)]
    with ExitStack() as stack:
        fs=[stack.enter_context(path.open("xb")) for path in files]
        for j,parts in enumerate(new):
            parent=bytes(32)
            for stage,body in enumerate(parts):
                blob=frame(name(role),128*j,c,stage,parent,body,crc)
                fs[stage].write(blob)
                parent=sha256(blob).digest()
    sizes=[f.stat().st_size for f in files]
    if sizes!=m["size"]:
        raise ValueError("unequal packet sizes")
    return dict(shape=[r,c],size=sizes,sha=[sha256_file(f) for f in files])


def rank(score,k):
    return score.argsort(dim=-1,descending=True,stable=True)[...,:k]


def groups(v):
    return v.reshape(v.shape[0],112,128).sum(-1)


def fit(a,index,crc,x):
    gate=weights(a.packs,index[name("gate")],"gate",[2],crc)[2]
    up=weights(a.packs,index[name("up")],"up",[2,3],crc)
    sig=[]; energy=torch.zeros(14336,device="cuda",dtype=torch.float64)
    for w in x:
        g=silu(linear(w,gate))
        flags=torch.zeros_like(g,dtype=torch.uint8).scatter_(1,rank(g.abs(),3584),1)
        sig.append(flags.reshape(4,16,-1).sum(1,dtype=torch.uint8).cpu().numpy())
        delta=(g*linear(w,up[3])).double()-(g*linear(w,up[2])).double()
        energy+=delta.square().sum(0)
    e=energy.cpu().numpy()
    p=channel_order(np.concatenate(sig).T)
    path=a.out/"order.u16"
    with path.open("xb") as f:f.write(p.tobytes())
    def static(order):
        return np.argsort(-e[order].reshape(112,128).sum(1),kind="stable")[:28].tolist()
    layout=dict(source=MANIFEST,fit=PINS["fit"],map=sha256_file(path),map_bytes=path.stat().st_size,
                static=static(p),original_static=static(np.arange(len(p))),
                matrices={k:repack(a.packs,a.out,k,index[name(k)],p,crc) for k in ("gate","up")})
    write(a.out/"layout.json",layout)
    return dict(layout=sha256_file(a.out/"layout.json"),map=layout["map"])


def inverse_clock(inv):
    vals={}
    for n in (1,64):
        y=torch.ones((n,len(inv)),device="cuda")
        buf=torch.empty_like(y)
        def op(): torch.index_select(y,1,inv,out=buf)
        for _ in range(20):op()
        start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(200):op()
        end.record();end.synchronize()
        vals[str(n)]=start.elapsed_time(end)*1000/200
    return vals


def evaluate(a,index,crc,x):
    layout=json.loads(bound_bytes(a.layout/"layout.json",a.layout_sha,65536))
    p=np.frombuffer(bound_bytes(a.layout/"order.u16",layout["map"],28672),"<u2")
    if (layout["source"]!=MANIFEST or layout["fit"]!=PINS["fit"] or
            not np.array_equal(np.sort(p),np.arange(14336))):
        raise ValueError("different fit")
    inv=torch.from_numpy(np.argsort(p)).cuda()
    original={}; learned={}
    for role,depths in (("gate",[2]),("up",[2,3])):
        original[role]=weights(a.packs,index[name(role)],role,depths,crc)
        learned[role]=weights(a.layout,layout["matrices"][role],role,depths,crc)
    down=weights(a.packs,index[name("down")],"down",[3],crc)[3]
    keys=("causal","static","oracle","original_causal","original_static","original_oracle")
    ledgers={k:[] for k in keys}; relax=[]; parity=0.
    for w in x:
        def forward(ws):
            g=silu(linear(w,ws["gate"][2]))
            choice=rank(groups(g.double().square()),28)
            return choice,g,g*linear(w,ws["up"][2]),g*linear(w,ws["up"][3])
        co,go,bo,fo=forward(original); cl,gl,bl,fl=forward(learned)
        for o,l in ((go,gl),(bo,bl),(fo,fl)):
            restored=l.index_select(1,inv)
            torch.testing.assert_close(restored,o,rtol=1e-4,atol=1e-4)
            parity=max(parity,(restored-o).abs().max().item())
        target=linear(fo,down)
        e0=(fo.double()-bo.double()).square()
        total=e0.sum().item()
        den=(linear(bo,down).double()-target.double()).square().sum().item()
        relax.append([total,e0.topk(3584).values.sum().item()])
        for old,chosen,static,base,full in (
                (False,cl,layout["static"],bl,fl),(True,co,layout["original_static"],bo,fo)):
            err=groups((full.double()-base.double()).square())
            ix=torch.as_tensor(static,device="cuda").expand(64,28)
            for key,selected in (("causal",chosen),("static",ix),("oracle",rank(err,28))):
                mask=torch.zeros_like(err,dtype=torch.bool).scatter_(1,selected,True)
                v=torch.where(mask.repeat_interleave(128,1),full,base)
                if not old:v=v.index_select(1,inv)
                residue=(linear(v,down).double()-target.double()).square().sum().item()
                ledgers[("original_" if old else "")+key].append(
                    [total,err.gather(1,selected).sum().item(),den,residue])
    write(a.out/"ledger.json",dict(arms=ledgers,channel=relax))
    return dict(layout=a.layout_sha,grade=gains(ledgers),ledger=sha256_file(a.out/"ledger.json"),
                relaxed_channel_oracle=np.sum(relax,0)[1]/np.sum(relax,0)[0],max_abs_parity=parity,
                inverse_gather_us=inverse_clock(inv),inverse_index_bytes=inv.numel()*inv.element_size(),
                inverse_scratch_bytes_per_token=4*len(inv),logical_refinement_bytes=28*index[name("up")]["size"][2]//112)


def main(a):
    from io import BytesIO
    ids=np.load(BytesIO(bound_bytes(a.panel,PINS[a.arm],65536)),allow_pickle=False)
    if ids.dtype!=np.int64 or ids.shape!=((32 if a.arm=="fit" else 64),65) or sha256_file(a.crc)!=CRC:
        raise ValueError("input mismatch")
    index=json.loads(bound_bytes(a.packs/"manifest.json",MANIFEST,1<<20))["matrices"]
    crc=native_checksum(a.crc)
    with wsl.gpu_lock(GPU),torch.inference_mode():
        idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
        torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
        x,context=boundary(a,index,crc,ids)
        v=fit(a,index,crc,x) if a.arm=="fit" else evaluate(a,index,crc,x)
    write(a.out/"result.json",dict(**v,context=context,arm=a.arm,panel=PINS[a.arm],gpu=GPU,idle=idle,
                                   sparse_physical_run=False))
    print(a.arm,sha256_file(a.out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=PINS)
    for k in ("model","packs","crc","panel","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--layout",type=Path);p.add_argument("--layout-sha")
    main(p.parse_args())
