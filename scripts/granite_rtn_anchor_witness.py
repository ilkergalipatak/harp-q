"""Prove the new in-memory endpoint across every expert and both deterministic panels."""
import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from audit_granite_control import GPU,read,require
from granite_interval_dev import DEV,GROUP_DEV
from granite_progressive_run import create,score
from granite_selected_cal import start
from harpq.granite_dev_replay import check_repeat
from harpq.granite_intervals import rtn
from harpq.granite_rtn_anchor import decode,encode
from harpq.integrity import sha256_file
from prepare_marian_bands import save

CONTROL="53217d1ddd6eadd4ab3641fd9702e88c6fcbee03e4eacae9a3a869add27a6855"


@torch.inference_mode()
def run(a):
    start(a.assets);model=create(SimpleNamespace(backend="dense",assets=a.assets),0)
    ctrl=read(a.reference/"audit.json",CONTROL)
    require(ctrl["promising_endpoint"] and not ctrl["progressive"],"incorrect numerical motivation")
    matrices=stripes=values=dot_checks=0;body_bytes=np.zeros(4,dtype="i8")
    h=sha256();rng=np.random.default_rng(620419)
    for i,layer in enumerate(model.model.layers):
        for part in ("input_linear","output_linear"):
            weights=getattr(layer.block_sparse_moe,part).weight
            for e in range(32):
                original=weights[e].float().cpu().numpy();rows,cols=original.shape
                out=np.empty_like(original);inspect=(i,e) in ((0,0),(23,31))
                prefix=[[] for _ in range(4)]
                for j in range(0,rows,128):
                    stages=encode(original[j:j+128]);out[j:j+128]=decode(stages,cols)
                    stripes+=1;body_bytes+=[len(p.body) for p in stages];h.update(stages[-1].digest)
                    if inspect:
                        for k in range(1,5):prefix[k-1].append(decode(stages[:k],cols))
                require(np.array_equal(out.view("u4"),rtn(original,8,32).view("u4")),"RTN8 endpoint mismatch")
                if inspect:
                    x=torch.from_numpy(rng.normal(size=(4,cols)).astype("f4")).cuda().bfloat16()
                    g=original.reshape(-1,32)
                    s=(abs(g).max(1,keepdims=True)/127).astype("f2").astype("f4")
                    idx=np.rint(abs(g)/np.where(s>0,s,1)).clip(0,127)
                    for k,z in enumerate(prefix,1):
                        step=4**(4-k);mid=np.floor(idx/step)*step+(step-1)*.5
                        oracle=np.copysign(s*mid,g).reshape(original.shape)
                        v=np.concatenate(z)
                        require(np.array_equal(v.view("u4"),oracle.view("u4")),"numeric prefix")
                        lhs=F.linear(x,torch.from_numpy(v).cuda().bfloat16())
                        rhs=F.linear(x,torch.from_numpy(oracle).cuda().bfloat16())
                        require(torch.equal(lhs,rhs),"GPU dot mismatch");dot_checks+=1
                weights[e].copy_(torch.from_numpy(out));matrices+=1;values+=out.size
    require((matrices,stripes,dot_checks)==(1536,12288,16),"missing matrices")
    quality=[]
    for k,pin,panel,j in (("A",DEV,a.panel_a,0),("B",GROUP_DEV,a.panel_b,2)):
        d=a.out/k;d.mkdir();quality.append(score(model,panel,d,pin,64))
        ref=a.reference/(k+"1")
        rec=read(ref/"result.json",ctrl["pins"][j])
        require(sha256_file(ref/"quality.npz")==rec["quality"] and rec["panel"]==pin,"wrong control scores")
        with np.load(d/"quality.npz",allow_pickle=False) as v,np.load(ref/"quality.npz",allow_pickle=False) as w:
            check_repeat({n:v[n] for n in v},{n:w[n] for n in w})
    save(a.out/"result.json",dict(gpu=GPU,control=CONTROL,quality=quality,matrices=matrices,stripes=stripes,
                                  weights=values,prefix_dot_checks=dot_checks,raw_body_bytes=body_bytes.tolist(),
                                  stage_digest=h.hexdigest(),physical=False,matched_targets=8192))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","panel_a","panel_b","reference","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
