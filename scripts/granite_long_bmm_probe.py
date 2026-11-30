"""Model-free, exact-layout cancellation probes of CUDA QK/AV for lengths 1..32."""
import argparse,itertools,json,os
import numpy as np
import torch
from audit_granite_control import require,GPU
from granite_dot_geometry import bf
from harpq.granite_bmm import reduce_lanes


def probe(seed,*,padded=False,nonunit=False):
    rng=np.random.default_rng(seed);results={}
    def data(shape):
        return (rng.integers(-7,8,size=shape)*np.exp2(rng.integers(-12,23,size=shape).astype("f4"))).astype("f4")
    def gpu(x):return torch.from_numpy(np.ascontiguousarray(x)).to("cuda",torch.bfloat16)
    for n in range(1,33):
        candidates=list(itertools.product((1,2,4,8,16,32),("strided","contiguous"),("half","adjacent"),(False,True) if padded else (False,)))
        err=np.zeros((2,len(candidates)),dtype="i8")
        for rep in range(8):
            def sample(shape):
                a=data(shape)
                if rep%2:
                    half=shape[-1]//2;a[...,half:2*half]=-a[...,:half]
                    a=rng.permuted(a,axis=-1)
                return a
            pk=sample((16,n,64));pv=sample((16,64,n))
            # Preserve the deployment batched-matmul layout, including transposed K.
            q=torch.ones((1,16,1,64),device="cuda",dtype=torch.bfloat16)
            k=gpu(pk)[None].transpose(-2,-1);v=gpu(pv.swapaxes(1,2))[None]
            alpha=torch.ones((1,16,1,n),device="cuda",dtype=torch.bfloat16)
            if nonunit:
                q=gpu(rng.normal(size=(1,16,1,64)).astype("f4"))
                alpha=gpu(rng.normal(size=(1,16,1,n)).astype("f4")).float().softmax(-1).bfloat16()
                pk=pk*q.float().cpu().numpy().reshape(16,1,64)
                pv=pv*alpha.float().cpu().numpy().reshape(16,1,n)
            for h,(x,z) in enumerate(((pk,q@k),(pv,alpha@v))):
                y=z.view(torch.uint16).cpu().numpy().reshape(x.shape[:-1])
                for j,(l,s,m,pad) in enumerate(candidates):
                    err[h,j]+=np.count_nonzero(bf(reduce_lanes(x,l,s,m,pad_power=pad))!=y)
        results[n]={}
        for j,(kind,legacy) in enumerate((("qk",(4,"contiguous","half")),("av",(2,"strided","half")))):
            results[n][kind]=dict(old=int(err[j,candidates.index((*legacy,False))]),minimum=int(err[j].min()),
                exact=["/".join(map(str,c[:3]))+("/padded" if c[3] else "") for c,v in zip(candidates,err[j],strict=True) if not v])
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("seed",type=int)
    p.add_argument("--padded",action="store_true");p.add_argument("--nonunit",action="store_true")
    require(os.environ["CUDA_VISIBLE_DEVICES"]==GPU and torch.cuda.device_count()==1,"GPU 0 only")
    torch.use_deterministic_algorithms(True);torch.set_num_threads(2)
    args=p.parse_args();print(json.dumps(probe(args.seed,padded=args.padded,nonunit=args.nonunit),sort_keys=True))
