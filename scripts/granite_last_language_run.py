"""Full teacher-forced language intervention; original experts available only for this diagnosis."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from audit_granite_control import read,require
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_selected import data
from granite_progressive_run import create
from granite_refinement_capture import Bank,DYNAMIC,words
from granite_rtn_stream import open_reader,MANIFEST
from granite_selected_cal import start
from granite_selected_run import Plan
from harpq.integrity import sha256_file
from prepare_marian_bands import save

class FinalBank(Bank):
    arm="dynamic"
    def forward(self,x,sizes):
        if self.arm=="dynamic":return super().forward(x,sizes)
        bank={"bf16":self.ref,"w8":self.high}[self.arm]
        return torch.cat([F.linear(z,bank[e]) for e,z in enumerate(x.split(sizes))])

class Routing(Plan):
    def route(self,module,args,out):
        super().route(module,args,out)
        gate=torch.empty_like(out[2]);gate[out[0]]=out[2];self.gates=words(gate.reshape(-1,8))

@torch.inference_mode()
def run(a):
    start(a.assets);root=a.root;model=create(SimpleNamespace(backend="dense",assets=a.assets),0)
    wire=root/"rtn-wire-v1";_,reader=open_reader(wire/"manifest.json",wire/"pack",a.lib)
    buf=np.empty(reader.max_payload,"u1");plans=[]
    for i,layer in enumerate(model.model.layers):
        b=layer.block_sparse_moe;plan=Routing("dynamic",[0]*32);plans.append(plan)
        b.router.register_forward_hook(plan.route)
        cls=FinalBank if i==23 else Bank
        for j,p in enumerate(("input_linear","output_linear")):setattr(b,p,cls(getattr(b,p).weight,plan,j,reader,buf,i))
    require(len(plans)==24,"unexpected depth")
    for label,pin,folder,oldpin in zip("AB",(DEV,GROUP_DEV),("dev","group-dev"),DYNAMIC,strict=True):
        rows=np.array(read(root/folder/"panel.json",pin)["rows"],dtype="<i8");require(rows.shape==(64,65),"wrong windows")
        d=root/"rtn-mixed-v1"/("dynamic-"+label);old=read(d/"result.json",oldpin)
        with data(d/"witness.npz",old["witness"]) as f:order=f["ordered"].reshape(64,64,24,8)
        with data(d/"quality.npz",old["quality"]) as f:loss,pred=f["loss"],f["pred"]
        dest=a.out/label;dest.mkdir();files={}
        for arm in ("dynamic","w8","bf16"):
            b.input_linear.arm=b.output_linear.arm=arm
            saved=[[] for _ in range(4)]
            for i,row in enumerate(rows):
                t=torch.from_numpy(row).cuda()
                z=model(input_ids=t[:-1][None],use_cache=False,output_router_logits=True).logits[0].double()
                nll=F.cross_entropy(z,t[1:],reduction="none").cpu().numpy();arg=z.argmax(1).cpu().numpy().astype("<i4")
                routes=np.stack([p.routes.pop() for p in plans],axis=1)
                gates=np.stack([p.gates for p in plans],axis=1)
                require(np.array_equal(routes,order[i]) and np.isfinite(nll).all(),"wrong ordered active experts or loss")
                if arm=="dynamic":require(np.array_equal(nll,loss[i]) and np.array_equal(arg,pred[i]),"different baseline")
                for p in plans:p.applied[0].clear();p.applied[1].clear()
                for lst,value in zip(saved,(nll,arg,routes,gates),strict=True):lst.append(value)
                if i%16==15:print(label,arm,i+1,flush=True)
            out=dest/(arm+".npz")
            with out.open("xb") as f:np.savez(f,**dict(zip(("loss","pred","routes","gates"),map(np.stack,saved),strict=True)))
            files[out.name]=sha256_file(out)
        save(dest/"receipt.json",dict(dynamic=oldpin,panel=pin,pack=MANIFEST,files=files))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","root","lib","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
