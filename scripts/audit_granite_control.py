"""Replay BF16 full-model token choices, all 24 routers and exact publisher byte ranges."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_marian_bands import read, require, GPU
from harpq.granite_experts import offsets
from harpq.integrity import sha256_file
from harpq.publication_assets import GRANITE


def audit(root,index_pin,pins):
    index=read(root/"index.json",index_pin)
    require(index["revision"]==GRANITE[1], "revision mismatch")
    runs=[]; logits=[]
    for arm,pin in zip(("original","demand"),pins,strict=True):
        d=root/arm;r=read(d/"result.json",pin)
        require((r["arm"],r["gpu"],r["pin"])==(arm,GPU,index_pin),"arm identity")
        file=d/"logits.npy";require(sha256_file(file)==r["logits"],"logits sha")
        z=np.load(file,allow_pickle=False)
        require(z.dtype==np.float32 and z.shape==(len(r["ids"]),49152) and np.isfinite(z).all(),"invalid logits")
        runs.append(r);logits.append(z)
    o,r=runs;n=len(r["ids"])
    require(all(o[k]==r[k] for k in ("ids","generated","routes")) and len(r["routes"])==24 and
            len(r["extents"])==24 and o["extents"]==[] and all(len(v)==4 for v in r["generated"]),
            "generation/routing divergence")
    bytes_by_token=[0]*n
    for i,(layer,parts) in enumerate(zip(r["routes"],r["extents"],strict=True)):
        require(len(layer)==n and len(parts)==2 and all(len(row)==8 and sorted(set(row))==row for row in layer),
                "wrong router cardinality")
        for block,name in zip(parts,("input","output"),strict=True):
            entry=index["tensors"][f"model.layers.{i}.block_sparse_moe.{name}_linear.weight"]
            for t,(ids,reads) in enumerate(zip(layer,block,strict=True)):
                expected=[[e,*offsets(entry[1],entry[2],e)] for e in ids]
                require(reads==expected,"non-router-selected expert was read")
                bytes_by_token[t]+=sum(x[-1] for x in reads)
    require(set(bytes_by_token)=={576<<20},"actual expert bytes mismatch")
    expert_params=24*32*(1024*1024+1024*512)
    require(o["resident_params"]-r["resident_params"]==expert_params,"expert storage still resident")
    err=float(np.max(abs(logits[0]-logits[1])))
    require(np.array_equal(logits[0],logits[1]),f"BF16 control is not bit-exact: {err}")
    return dict(index=index_pin,pins=pins,revision=GRANITE[1],forwards=n,generated=r["generated"],
                routers=n*24,expert_file_ranges=n*24*8*2,expert_file_bytes_per_token=bytes_by_token[0],
                dense_expert_bytes_per_token_if_scanned=24*32*3*(1<<20),max_abs_logit=err,
                resident_parameters=[v["resident_params"] for v in runs],
                torch_peak_allocated=[v["peak_allocated"] for v in runs],quantized=False,
                read_scope="authenticated buffered pread, no physical-device traffic claim")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    p.add_argument("index_pin");p.add_argument("pins",nargs=2);a=p.parse_args()
    print(json.dumps(audit(a.root,a.index_pin,a.pins),sort_keys=True,allow_nan=False))
