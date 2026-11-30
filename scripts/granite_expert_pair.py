"""Forecast selected-only paired expert reads from authenticated physical projection traces."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_granite_control import read,require
from granite_residence_floor import QUAL
from harpq.granite_extent import span
from harpq.integrity import sha256_file


def trace_bill(t):
    t=np.asarray(t)
    if t.ndim!=6 or t.shape[-3:]!=(2,8,8) or min(t.shape[:3])<1 or not np.issubdtype(t.dtype,np.integer):
        raise ValueError("expected request, position, layer, projection, eight experts, fields")
    a,b=t[:,:,:,0],t[:,:,:,1]
    require(np.array_equal(a[...,[0,1,3,4,7]],b[...,[0,1,3,4,7]]) and
            np.all(a[...,0]==np.arange(t.shape[2])[None,None,:,None]) and
            np.all((0<=a[...,1]) & (a[...,1]<32)) and np.all(np.diff(a[...,1],axis=-1)>0)
            and np.array_equal(a[...,3],a[...,4]) and np.isin(a[...,3],[3,4]).all()
            and np.isin(a[...,7],[0,1,2]).all(),"mismatched routed expert, depth, layer or tier")
    for p,(part,v) in enumerate((("input",a),("output",b))):
        require(np.all(v[...,2]==p),"wrong projection")
        for tier in range(3):
            for depth in (3,4):
                _,n,h,_=span(part,tier,depth)
                mask=(a[...,3]==depth)&(a[...,7]==tier)
                require(np.all(v[...,5][mask]==n) and np.all(v[...,6][mask]==h),"changed transfer")
    pair=a[...,5]+b[...,5]
    return dict(extent_reads=int(np.count_nonzero(t[...,5])),projected_reads=int(np.count_nonzero(pair)),
                file_h2d=t[...,5:7].sum(axis=(0,1,2,3,4)).tolist(),
                max_one_expert_read=int(pair.max()),max_deferred_output=int(b[...,5].sum(-1).max()))


def study(root):
    qual=read(root/"qualification.json",QUAL)
    results={}
    for budget in ("tight","wide"):
        physical=qual["budgets"][budget]["qualification"]["extents"]
        waves=[]
        for k,pin in enumerate(physical["workers"]):
            d=root/budget/f"q-extents-{k}";m=read(d/"period.json",pin)
            require(m["rc"]==0 and m["layout"]=="extents" and m["positions"]==32 and
                    sha256_file(d/"io.txt")==m["io"] and sha256_file(d/"routes.bin")==m["routes"],
                    "unbound physical trace")
            t=np.loadtxt(d/"io.txt",dtype="i8").reshape(10,32,24,2,8,8)[2:]
            ids=np.fromfile(d/"routes.bin",dtype="<i4").reshape(10,32,24,8)[2:]
            selected=t[:,:,:,0,:,1]
            high=(selected[...,None]==ids[...,None,:2]).any(-1)
            require(np.array_equal(selected,np.sort(ids,axis=-1)) and
                    np.array_equal(t[:,:,:,0,:,3],3+high),"non-routed expert or wrong priority")
            waves.append(t)
        require(len(waves)==2,"missing wave")
        t=np.concatenate(waves)
        whole=trace_bill(t);decode=trace_bill(t[:,16:])
        calls=physical["opens_reads_file_offsets"]
        require(whole["file_h2d"]==physical["whole_file_h2d"] and decode["file_h2d"]==physical["file_h2d"]
                and calls[:3]==[decode["extent_reads"],decode["extent_reads"],decode["file_h2d"][0]],
                "not the qualified physical denominator")
        results[budget]=dict(whole=whole,decode=decode,
                             screen_pass=4*decode["projected_reads"]<=3*decode["extent_reads"])
    return dict(qualification=QUAL,requests=16,decode_positions=256,forecast_only=True,budgets=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path);a=p.parse_args()
    print(json.dumps(study(a.archive),sort_keys=True,allow_nan=False))
