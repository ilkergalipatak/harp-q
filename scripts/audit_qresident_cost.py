"""Bind cold external observations and ready-DMA geometry; neither is a model quality metric."""
from argparse import ArgumentParser
import json
from pathlib import Path
import statistics
from audit_qcompact import GPU,MANIFEST,PKG,read,require,verify_admission
from audit_qcompact_external import audit as external
from qresident_dma import geometry

WARM="dd2e9c5ed5facb3905adec0e059c2c0d2d9fcdedb0f07f4184d9c620ca8f23e0"

def audit(root,previous,swap,anchor,cold_pin,dma_pin):
    clocks=external(root/"external",swap,cold_pin)
    old=read(previous/"external/result.json",WARM);r=read(root/"external/result.json",cold_pin)
    require("private_copy" in r and r["answers"]==old["answers"] and r["client"]==old["client"])
    cold={k:v["scope"] for k,v in r["runs"].items()}
    row=read(root/"dma.json",dma_pin);verify_admission(GPU,row["idle"])
    require((row["gpu"],row["manifest"],row["package"])==(GPU,MANIFEST,PKG))
    cases=geometry(anchor,swap);require(set(row["cases"])==set(cases))
    out={};headroom={}
    for name,seq in cases.items():
        case=row["cases"][name];require(case["reads"]==seq and len(case["ns"])==12)
        require(all(len(x)==2 and all(type(v)==int and v>0 for v in x) for x in case["ns"]))
        wall,device=[statistics.median(x[i] for x in case["ns"])/1e6 for i in range(2)]
        require((wall,device)==(case["median_wall_ms"],case["median_device_ms"]))
        out[name]=dict(median_ms=wall,median_cuda_ms=device,bytes=sum(seq),copies=len(seq),
                       wall_GBps=sum(seq)/wall/1e6)
        if name.endswith("-base"):
            # Conditional diagnostic, not a physical PCIe bound. Even the fastest
            # ready-pinned trial, no optional transfer/compute/IO, must be priced.
            best=sum(seq)/min(x[0] for x in case["ns"])
            layers=11 if name.startswith("small") else 23
            headroom[name]={k:round(max(0,sum(seq)-best*clocks[f"{layers}-{k}"]["mean_ms"]*1e6))
                            for k in ("wiki","play")}
    return dict(dma=out,cold=clocks,scope=cold,base_bytes_to_avoid_at_fastest_observed=headroom,
                cuda_model_mib={k:v["cuda_weight_mib"] for k,v in r["runs"].items()})

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("root","previous","swap","anchor"):p.add_argument(k,type=Path)
    p.add_argument("cold_pin");p.add_argument("dma_pin");a=p.parse_args()
    print(json.dumps(audit(a.root,a.previous,a.swap,a.anchor,a.cold_pin,a.dma_pin),sort_keys=True,allow_nan=False))
