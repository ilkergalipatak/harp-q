"""Shape-only CUDA/rounding controls. No publisher tensors, routes, scores or token IDs."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
import torch
from granite_dot_geometry import bf,seq,simulate,tree


def cancel(rng,m,n):
    left=(rng.integers(-7,8,(m,n//2))*np.exp2(rng.integers(-9,21,(m,n//2)).astype("f4"))).astype("f4")
    right=-left.copy();right[:,0]+=.125
    return rng.permuted(np.concatenate((left,right),axis=1),axis=1)


def tensor(x):return torch.from_numpy(x).to("cuda",torch.bfloat16)


def run(out):
    torch.use_deterministic_algorithms(True);results=[]
    for seed in (256019,812379):
        rng=np.random.default_rng(seed);v=tensor(np.ones(1024,"f4"))
        w=tensor(cancel(rng,1024,1024));big=w.repeat(48,1)
        small=tensor(cancel(rng,8*6,64)).reshape(1,8,6,64)
        k=small.repeat_interleave(2,dim=1)
        q=torch.ones((1,16,1,64),device="cuda",dtype=w.dtype)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as p:
            z=torch.nn.functional.linear(v[None,None],big)
            s=torch.matmul(q,k.transpose(2,3))
            c=torch.matmul(s,k)
        if seed==256019:p.export_chrome_trace(str(out/"synthetic.json"))
        mat=w.float().cpu().numpy();ref=z.view(torch.uint16).cpu().numpy().reshape(48,1024)
        assert np.all(ref==ref[:1])
        styles=("linear","vector","across","across_pair","across_half","pair_seq","half_seq")
        head=sorted((int(np.sum(simulate(mat,i,j,h,16)!=ref[0])),i,j,h) for i,j,h in
                    itertools.product((1,2,4,8,16,32,64),styles,("pair","half")))
        mat=k.float().cpu().numpy().reshape(-1,64);ref=s.view(torch.uint16).cpu().numpy().reshape(-1)
        opts={"serial":seq(mat),"pair":tree(mat,False),"halves":tree(mat,True)}
        for chunk in (2,4,8,16,32):
            a=mat.reshape(len(mat),-1,chunk);b=a.swapaxes(1,2)
            for form,data in (("adj",a),("apart",b)):
                for style in ("serial","pair","half"):
                    x=seq(data) if style=="serial" else tree(data,style=="half")
                    for outer in ("serial","pair","half"):
                        opts[f"{form}{chunk}:{style}:{outer}"]=seq(x) if outer=="serial" else tree(x,outer=="half")
        qk=sorted((int(np.sum(bf(x)!=ref)),name) for name,x in opts.items())
        results.append(dict(seed=seed,head=[x for x in head if x[0]==head[0][0]],qk=[x for x in qk if x[0]==qk[0][0]]))
    with (out/"geometry.json").open("x") as f:json.dump(results,f,sort_keys=True)
    print(results)
    for row in json.loads((out/"synthetic.json").read_text())["traceEvents"]:
        if row.get("cat")=="kernel":print(row["name"],row["args"].get("block"),row["args"].get("grid"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);run(p.parse_args().out)
