"""Development-only, real packet/BF16 counterfactuals; never mount originals in serving."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from audit_granite_control import read,require
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_selected import data
from granite_progressive_run import create
from granite_rtn_stream import device_weight,open_reader,MANIFEST
from granite_selected_cal import start
from granite_selected_run import DenseExperts,Plan
from harpq.granite_progressive import name_for
from harpq.granite_rtn_wire import projection_bill
from harpq.integrity import sha256_file
from prepare_marian_bands import save

DYNAMIC=("db5e1c0957be15aac6cf34b4c188a60196ccd0a8dc639eaac46b48cf507ac0c6",
         "c6a2f41f0437a2eded4b987a1ff54c7362f0f1997c4c2579435a84a108353d57")

class Bank(DenseExperts):
    def __init__(self,ref,plan,part,reader,buf,layer):
        nn.Module.__init__(self)
        self.plan,self.part=plan,part
        self.register_buffer("ref",ref.detach())
        for key in ("low","high"):self.register_buffer(key,torch.empty_like(ref))
        label=("input","output")[part]
        for e in range(32):
            n=name_for(layer,e,label)
            d,physical,used=reader.load(n,4,buf)
            require(d==4 and (physical,used)==projection_bill(label,4),"incomplete expert frame")
            raw=torch.from_numpy(buf[:used]).cuda()[None]
            for depth,bank in ((3,self.low),(4,self.high)):
                width=projection_bill(label,depth)[1]
                bank[e].copy_(device_weight(raw[:,:width],*ref[e].shape,depth)[0])

def words(x):return x.contiguous().view(torch.int16).cpu().numpy().view("<u2")

class Capture:
    def __init__(self,block,layer,reader,buf):
        self.layer=layer;plan=Plan("dynamic",[0]*32)
        for j,p in enumerate(("input_linear","output_linear")):
            setattr(block,p,Bank(getattr(block,p).weight,plan,j,reader,buf,layer))
        block.router.register_forward_hook(plan.route)
        block.router.register_forward_hook(self.router)
        block.register_forward_hook(self.finish)

    def router(self,module,args,out):self.x,self.dispatch=args[0],out

    def finish(self,block,args,out):
        order,index,gates,sizes,logits=self.dispatch
        ids=logits.topk(8,dim=1).indices
        self.ids[:]=ids.cpu().numpy();self.inputs[:]=words(self.x)
        w=torch.empty_like(gates);w[order]=gates;self.gates[:]=words(w.reshape(64,8))
        require(torch.equal(index,order//8) and torch.equal(ids.flatten()[order],
                torch.arange(32,device=index.device).repeat_interleave(torch.tensor(sizes,device=index.device))),
                "dispatch order does not match router")
        chunks=self.x[index].split(sizes)
        lane=[]
        for k,name in enumerate(("ref","low","high")):
            up=getattr(block.input_linear,name);down=getattr(block.output_linear,name)
            grouped=[]
            for e,x in enumerate(chunks):
                if not len(x):continue
                a,b=F.linear(x,up[e]).chunk(2,dim=-1)
                grouped.append(F.linear(block.activation(a)*b,down[e]))
            y=torch.cat(grouped);lane.append(y)
            raw=torch.empty_like(y);raw[order]=y
            self.raw[k]=words(raw.reshape(64,8,-1))
        y=torch.where((order%8<2)[:,None],lane[2],lane[1])*gates[:,None]
        actual=torch.zeros_like(self.x).index_add(0,index,y)
        require(torch.equal(actual,out[0].reshape_as(actual)),"packed counterfactual mix differs from live block")

@torch.inference_mode()
def capture(a):
    start(a.assets);root=a.root;study=a.out
    model=create(SimpleNamespace(backend="dense",assets=a.assets),0)
    wire=root/"rtn-wire-v1";_,reader=open_reader(wire/"manifest.json",wire/"pack",a.lib)
    buf=np.empty(reader.max_payload,"u1")
    hooks=[Capture(l.block_sparse_moe,i,reader,buf) for i,l in enumerate(model.model.layers)]
    require(len(hooks)==24,"wrong model depth")
    for label,pin,panel,arm_pin in zip("AB",(DEV,GROUP_DEV),("dev","group-dev"),DYNAMIC,strict=True):
        dest=study/label;dest.mkdir()
        rows=np.array(read(root/panel/"panel.json",pin)["rows"],dtype="<i8")
        arm=root/"rtn-mixed-v1"/("dynamic-"+label);record=read(arm/"result.json",arm_pin)
        require(record["panel"]==pin and rows.shape==(64,65),"wrong panel")
        with data(arm/"witness.npz",record["witness"]) as f:ordered=f["ordered"][:512].reshape(8,64,24,8)
        with data(arm/"quality.npz",record["quality"]) as f:loss,pred=f["loss"][:8],f["pred"][:8]
        files={}
        for i in range(8):
            rawpath=dest/f"expert-{i}.npy";meta=dest/f"input-{i}.npz"
            raw=np.lib.format.open_memmap(rawpath,mode="w+",dtype="<u2",shape=(24,3,64,8,1024))
            ids=np.empty((24,64,8),"u1");gate=np.empty(ids.shape,"<u2");x=np.empty((24,64,1024),"<u2")
            for l,h in enumerate(hooks):h.raw,h.ids,h.gates,h.inputs=raw[l],ids[l],gate[l],x[l]
            t=torch.from_numpy(rows[i]).cuda()
            z=model(input_ids=t[:-1][None],use_cache=False,output_router_logits=True).logits[0].double()
            nll=F.cross_entropy(z,t[1:],reduction="none").cpu().numpy()
            require(np.array_equal(ids.transpose(1,0,2),ordered[i]) and np.array_equal(loss[i],nll)
                    and np.array_equal(pred[i],z.argmax(1).cpu().numpy()),"archived dynamic path diverged")
            raw.flush()
            with meta.open("xb") as f:np.savez(f,ids=ids,gate=gate,x=x,tokens=rows[i],loss=nll)
            files.update({p.name:sha256_file(p) for p in (rawpath,meta)})
            print(label,i,"exact",flush=True)
        save(dest/"receipt.json",dict(panel=pin,dynamic=arm_pin,pack=MANIFEST,files=files))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","root","lib","out"):p.add_argument(k,type=Path)
    capture(p.parse_args())
