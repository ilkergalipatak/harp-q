"""Factor the two measured context mismatches on GPU 0 without rerunning the experts."""
import argparse,json,math,os
from pathlib import Path
import numpy as np
import torch
from audit_granite_control import read,require,GPU
from granite_attention_diagnosis import floats,rounded,t
from granite_dot_geometry import tree,seq,simulate
from harpq.granite_shared import geometry
from harpq.integrity import sha256_file

LOC="6b41d63fb7ccd13874206b3eabce64aa8e4e8216e01f38d457360f25d82a5259"

def run(root):
    loc=read(root/"boundaries.json",LOC)
    require(os.environ["CUDA_VISIBLE_DEVICES"]==GPU and torch.cuda.device_count()==1,"GPU 0 required")
    torch.use_deterministic_algorithms(True);torch.set_num_threads(2)
    def views(name,n,pin):
        f=root/name/"boundary.bin";require(sha256_file(f)==pin,"changed boundary")
        return np.memmap(f,"<u2",mode="r").reshape(n,32,24,6,1024)
    a=views("oracle-debug",18,loc["dense_boundary"]);b=views("native-debug",2,loc["native_boundary"])
    path=root.parent/"full-v1/shared";pins=path/"shared.pins"
    require(sha256_file(pins)=="7f2f5202794da64f77511c59604bff2fc039453f71445cea0b94ce2fa0e0c059","wrong shared weights")
    from hashlib import sha256
    with (path/"shared.bf16").open("rb") as f:
        require(b"".join(sha256(c).digest() for c in iter(lambda:f.read(1<<20),b""))==pins.read_bytes(),"invalid shared chunks")
    bank=np.memmap(path/"shared.bf16","<u2",mode="r");off=0;ws={}
    for name,shape in geometry():
        n=math.prod(shape);ws[name]=bank[off:off+n].reshape(shape);off+=n
    results=[]
    for i,h in enumerate(loc["first"]):
        p=h["position"];l=h["layer"];q=h["history"];width=p+1
        require(h["op"]=="context" and np.array_equal(a[q,:width,l,1],b[i,:width,l,1]),"not an isolated context")
        x=floats(a[q,:width,l,1]);values={};linear={}
        for name in "qkv":
            w=floats(ws[f"model.layers.{l}.self_attn.{name}_proj.weight"])
            gpu=t(w);proj=torch.stack([torch.nn.functional.linear(t(row)[None],gpu)[0] for row in x])
            linear[name]=int(sum((simulate(w*row,1,"linear","half")!=out).sum() for row,out in zip(x,proj.view(torch.uint16).cpu().numpy(),strict=True)))
            values[name]=proj.reshape(width,-1,64)
        freq=1/(1500000**(torch.arange(0,64,2).float()/64));theta=torch.arange(width,device="cuda")[:,None]*freq.cuda()[None]
        cs=theta.cos().bfloat16()[:,None,:];sn=theta.sin().bfloat16()[:,None,:]
        def rot(x):
            u,v=x.chunk(2,-1);return torch.cat((u*cs-v*sn,v*cs+u*sn),dim=-1)
        Q=rot(values["q"])[-1].reshape(1,16,1,64)
        K=rot(values["k"]).repeat_interleave(2,1).transpose(0,1).contiguous()[None]
        V=values["v"].repeat_interleave(2,1).transpose(0,1).contiguous()[None]
        def arr(v):return v.float().cpu().numpy()
        raw=(Q@K.transpose(-2,-1));s=(raw/64).float().reshape(16,width)
        gate=s.softmax(-1).bfloat16();ref=arr(gate.reshape(1,16,1,width)@V).reshape(16,64)
        pre=floats(a[q,p,l,2]).reshape(16,64);native=floats(b[i,p,l,2]).reshape(16,64)
        require(np.array_equal(ref,pre),"independent attention did not reconstruct dense capture")
        products=arr(Q)[0]*arr(K)[0]
        qk=rounded(tree(seq(products.reshape(16,width,4,16)),True))
        stride=max(8,1<<(width-1).bit_length());ex=(s-s.amax(1,keepdim=True)).exp()
        z=torch.nn.functional.pad(ex,(0,stride-width))
        d=stride//2
        while d:z=z+z[:,torch.arange(stride,device="cuda")^d];d//=2
        soft=(ex/z[:,:width]).bfloat16();v=(arr(gate)[:,:,None]*arr(V)[0]).transpose(0,2,1)
        reduced=rounded(seq(v[:,:,::2])+seq(v[:,:,1::2]))
        results.append(dict(history=q,position=p,layer=l,gemv=linear,qk_errors=int((qk!=arr(raw).reshape(16,width)).sum()),
            softmax_errors=int((soft!=gate).sum().item()),two_chain_vs_dense=int((reduced!=pre).sum()),
            two_chain_vs_native=int((reduced!=native).sum()),serial_vs_dense=int((rounded(seq(v))!=pre).sum())))
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    print(json.dumps(run(p.parse_args().root),sort_keys=True))
