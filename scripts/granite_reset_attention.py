"""Outside-worker diagnostic: replay the earliest differing attention context, not expert routing."""
import argparse,math
from pathlib import Path
import numpy as np
import torch
from granite_attention_diagnosis import floats,rounded,t
from granite_dot_geometry import seq,tree,simulate
from harpq.granite_shared import geometry
from harpq.integrity import sha256_file


def run(bank,root):
    files=[root/d/"boundary.bin" for d in ("ref-diagnostic","native-diagnostic")]
    seals=["acd4f35907b62a3f97cfa31264d95fc581c10fc2141d20baab0a29dd4330a0f5",
           "761fc9cb944e279ade5236d778598596dce1f4359d66933ded0f16d70da13946"]
    if list(map(sha256_file,files))!=seals:raise ValueError("unexpected boundaries")
    x,y=[np.fromfile(f,"<u2").reshape(14,24,6,1024) for f in files]
    first=np.argwhere(x!=y)[0].tolist()
    if first!=[13,9,2,583]:raise ValueError("wrong first differing boundary")
    norm=floats(x[7:,9,1]);bank=np.memmap(bank,dtype="<u2",mode="r");off=0;weights={}
    for name,shape in geometry():
        n=math.prod(shape)
        if name.startswith("model.layers.9.self_attn."):weights[name.split(".")[4]]=floats(bank[off:off+n].reshape(shape))
        off+=n
    vals={};torch.use_deterministic_algorithms(True)
    for proj in ("q","k","v"):
        w=weights[proj+"_proj"];v=torch.cat([torch.nn.functional.linear(t(row)[None],t(w)) for row in norm])
        native=np.stack([simulate(w*row,1,"linear","half") for row in norm])
        print(proj,"projection mismatch",int((native!=v.view(torch.uint16).cpu().numpy()).sum()));vals[proj]=v.reshape(7,-1,64)
    freq=1/(1500000**(torch.arange(0,64,2).float()/64));phase=torch.arange(7,device="cuda")[:,None]*freq.cuda()[None]
    cs=phase.cos().bfloat16()[:,None,:];sn=phase.sin().bfloat16()[:,None,:]
    def rotate(v):
        a,b=v.chunk(2,dim=-1)
        return torch.cat((a*cs-b*sn,b*cs+a*sn),dim=-1)
    q=rotate(vals["q"])[-1].reshape(1,16,1,64)
    k=rotate(vals["k"]).repeat_interleave(2,1).transpose(0,1).contiguous()[None]
    v=vals["v"].repeat_interleave(2,1).transpose(0,1).contiguous()[None]
    score=q@k.transpose(-2,-1);gate=(score/64).float().softmax(-1).bfloat16()
    want=(gate@v)[0,:,0].float().cpu().numpy()
    def array(v):return v.float().cpu().numpy()
    products=array(q)[0]*array(k)[0]
    qk=rounded(tree(seq(products.reshape(16,7,4,16)),True))
    expected=array(score).reshape(16,7);print("qk",np.argwhere(qk!=expected).tolist())
    sc=t(qk).float()/64;ex=(sc-sc.amax(1,keepdim=True)).exp();z=torch.nn.functional.pad(ex,(0,1))
    for stride in (4,2,1):z=z+z[:,torch.arange(8,device="cuda")^stride]
    alpha=(ex/z[:,:7]).bfloat16();oracle=gate.reshape(16,7)
    print("gate",torch.nonzero(alpha!=oracle).tolist())
    prods=(array(oracle)[:,:,None]*array(v)[0]).transpose(0,2,1)
    vserial=rounded(seq(prods));ref=floats(x[13,9,2]).reshape(16,64);old=floats(y[13,9,2]).reshape(16,64)
    print("reconstructed vs ref",np.argwhere(want!=ref).tolist()[:20],
          "serial value reduction vs torch",np.argwhere(vserial!=want).tolist()[:20],
          "serial vs native",np.argwhere(vserial!=old).tolist()[:20],
          "first products",prods[9,7].tolist())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("bank","root"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
