"""Full routing-tape interventions on already qualified W6 interpretations, development only."""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from audit_granite_control import read,require
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_pair import ledger
from granite_centroid_language import build_banks
from granite_refinement_capture import words
from granite_route_probe import dispatch
from harpq.integrity import sha256_file
from localize_granite_centroid import artifacts,PIN
from prepare_marian_bands import save

@torch.inference_mode()
def run(a):
    model,banks,plans=build_banks(a);current="M";study=a.fit/"language-v1"
    require(sha256_file(study/"receipts.sha256")==PIN,"wrong original study")
    pins=ledger(study/"receipts.sha256")
    for panel,path,pin in zip("AB",("dev","group-dev"),(DEV,GROUP_DEV),strict=True):
        rows=np.array(read(a.root/path/"panel.json",pin)["rows"],dtype="<i8")
        require(rows.shape==(64,65),"invalid panel");out=a.out/panel;out.mkdir()
        ref={k:artifacts(study,pins,panel,v) for k,v in (("M","midpoint"),("C","centroid"))}
        tapes={};natural={};files={}
        for arm in ("M","C","MM","CC","MC","CM"):
            if current!=arm[0]:
                for b in banks:b.low,b.alternate=b.alternate,b.low
                current=arm[0]
            recording=len(arm)==1;donor=arm[-1]
            if recording:tapes[arm]=np.empty((64,24,64,32),"<f4")
            hooks=[];gates=[None]*24
            for layer,l in enumerate(model.model.layers):
                def hook(m,args,orig,layer=layer):
                    logits=orig[4] if recording else tape[layer]
                    require(logits.shape==(64,32) and torch.isfinite(logits).all(),"invalid logits")
                    parts=dispatch(logits,logits,args[0].dtype)
                    if recording:
                        require(all(torch.equal(x,y) for x,y in zip(parts[:3],orig[:3],strict=True))
                                and parts[3]==orig[3],"cannot reproduce natural dispatch")
                        tapes[arm][i,layer]=logits.cpu().numpy()
                    raw=torch.empty_like(parts[2]);raw[parts[0]]=parts[2]
                    gates[layer]=words(raw.reshape(64,8))
                    return None if recording else (*parts,logits)
                hooks.append(l.block_sparse_moe.router.register_forward_hook(hook,prepend=True))
            saved={k:[] for k in ("loss","pred","routes","gates","depth")}
            for i,row in enumerate(rows):
                if not recording:tape=torch.from_numpy(tapes[donor][i]).cuda()
                t=torch.from_numpy(row).cuda()
                z=model(input_ids=t[:-1][None],use_cache=False,output_router_logits=True).logits[0].double()
                loss=F.cross_entropy(z,t[1:],reduction="none").cpu().numpy();pred=z.argmax(1).cpu().numpy().astype("<i4")
                ids=np.stack([p.routes.pop() for p in plans],axis=1)
                bits=np.stack([[v.pop() for v in p.applied] for p in plans],axis=1)
                require(bits.shape==(2,24,64) and np.all(bits==3)
                        and np.array_equal(ids,ref[donor][2].reshape(64,64,24,8)[i]),"incorrect packet choices")
                g=np.stack(gates,axis=1)
                if recording or arm[0]==donor:
                    require(np.array_equal(loss,ref[donor][0][i]) and np.array_equal(pred,ref[donor][1][i]),
                            "self tape differs from archived control")
                if not recording:require(np.array_equal(g,natural[donor][i]),"mixture coefficients drifted")
                for k,v in zip(saved,(loss,pred,ids,g,bits),strict=True):saved[k].append(v)
            for h in hooks:h.remove()
            if recording:natural[arm]=np.stack(saved["gates"])
            f=out/(arm+".npz")
            with f.open("xb") as dest:np.savez(dest,**{k:np.stack(v) for k,v in saved.items()})
            files[f.name]=sha256_file(f);print(panel,arm,"verified",flush=True)
        save(out/"receipt.json",dict(panel=pin,files=files,control=PIN,weights=sha256_file(a.out/"weights.json")))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","root","lib","fit","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
