"""Shape-matched RMS variance reduction on synthetic BF16, no text or model assets."""
import numpy as np
import torch
from granite_dot_geometry import seq,tree


def variances(x):
    sq=np.square(x);out={}
    out["legacy"]=tree(seq(sq.reshape(-1,4,256).transpose(0,2,1)),True)/1024
    for width in (2,4,8):
        parts=seq(sq.reshape(len(x),-1,width))
        while parts.shape[1]>32:
            n=parts.shape[1]//2;parts=parts[:,:n]+parts[:,n:]
        out[f"contiguous{width}"]=tree(parts,False)/1024
    return out


def run():
    torch.use_deterministic_algorithms(True)
    for seed in (620421,620422):
        rng=np.random.default_rng(seed)
        raw=rng.normal(size=(2048,1024)).astype("f4")*np.exp2(rng.integers(-4,5,(2048,1024)).astype("f4"))
        x=torch.from_numpy(raw).cuda().bfloat16().float()
        # Exactly one row per mean call, as in single-token inference.
        ref=torch.stack([v.view(1,1,1024).square().mean(-1).reshape(()) for v in x]).cpu().numpy()
        candidates=variances(x.cpu().numpy())
        errors={key:int(np.count_nonzero(value!=ref)) for key,value in candidates.items()}
        print(seed,errors,flush=True)
        if errors["contiguous4"] or any(not v for k,v in errors.items() if k!="contiguous4"):
            raise ValueError("RMS reduction geometry changed")


if __name__=="__main__":run()
