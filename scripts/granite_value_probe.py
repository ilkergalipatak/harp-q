"""Identify short attention-value reduction trees from triple cancellation, without model data."""
import itertools
import numpy as np
import torch
from granite_dot_geometry import bf,seq
from harpq.granite_bmm import triple_batches


def multiply(values):
    # Keep the actual bmm layout; do not batch synthetic cases into a different GEMM.
    h,n,j=values.shape
    ones=torch.ones((1,h,1,n),device="cuda",dtype=torch.bfloat16)
    v=torch.from_numpy(values.copy()).to("cuda",torch.bfloat16)
    return (ones@v[None])[0,:,0].float().cpu().numpy()


def identify(n):
    near={}
    for combos in triple_batches(n):
        test=np.zeros((16,n,64),"f4")
        for i,trio in enumerate(combos):
            for m,s in enumerate(trio):
                h,j=divmod(i*3+m,64);a,b=[t for t in trio if t!=s]
                test[h,a,j],test[h,b,j],test[h,s,j]=2**22,-(2**22),.03125
        out=multiply(test)
        for i,trio in enumerate(combos):
            survivors=[s for m,s in enumerate(trio) if out[divmod(i*3+m,64)]==.03125]
            if len(survivors)!=1:raise ValueError(f"not a binary FP32 tree: {n} {trio} {survivors}")
            near[trio]=set(trio)-set(survivors)
    def leaves(t):return leaves(t[0])|leaves(t[1]) if isinstance(t,tuple) else {t}
    nodes=list(range(n))
    while len(nodes)>1:
        for a,b in itertools.combinations(nodes,2):
            left,right=leaves(a),leaves(b)
            if all(near[tuple(sorted((i,j,k)))]=={i,j} for i in left for j in right for k in set(range(n))-left-right):
                nodes.remove(a);nodes.remove(b);nodes.append((a,b));break
        else:raise ValueError("no consistent reduction tree")
    return nodes[0]


def reduce(x,t):
    return reduce(x,t[0])+reduce(x,t[1]) if isinstance(t,tuple) else x[:,t,:]


def same_component_control():
    """Only move the three nonzero terms; keep every compared output at identical coordinates."""
    import json
    torch.use_deterministic_algorithms(True);torch.set_num_threads(2)
    report={}
    for n in (13,23,24,25):
        result=[]
        for terms in itertools.permutations((float(2**22),float(-2**22),.03125)):
            x=np.zeros((16,n,64),"f4")
            for j,v in enumerate(terms):x[:,j,:]=v
            y=multiply(x)
            if not np.all(y==y[0,0]):raise ValueError("output topology varies across coordinates")
            result.append(float(y[0,0]))
        report[n]=result
    print(json.dumps(report,sort_keys=True))


def run():
    torch.use_deterministic_algorithms(True)
    for n in range(1,8):
        tree=identify(n);errors=[]
        for seed in (385777,781201):
            rng=np.random.default_rng(seed);serial=chosen=0
            for _ in range(16):
                x=(rng.integers(-7,8,(16,n,64))*np.exp2(rng.integers(-9,21,(16,n,64)).astype("f4"))).astype("f4")
                if n>=3:
                    x[:,1,:]=-x[:,0,:];x=rng.permuted(x,axis=1)
                ref=bf(multiply(x))
                v=x.transpose(0,2,1)
                lanes=seq(v[:,:,::2])+seq(v[:,:,1::2])
                if not np.array_equal(lanes,reduce(x,tree)):raise ValueError("expected two interleaved lanes")
                serial+=int((bf(seq(v))!=ref).sum());chosen+=int((bf(lanes)!=ref).sum())
            errors.append((serial,chosen))
        print(n,tree,errors,flush=True)
        if any(chosen or (n>=3 and not serial) for serial,chosen in errors):raise ValueError("tree did not generalize")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--same-component",action="store_true")
    if p.parse_args().same_component:same_component_control()
    else:run()
