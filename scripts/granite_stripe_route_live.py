"""Width-one physical replay. No dense endpoint, original weights, capture outputs or score targets."""
import argparse
from collections import OrderedDict
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from harpq.granite_progressive import name_for
from harpq.granite_stripe_route import rows_for
from harpq.granite_stripe_ranges import fetch
from granite_rtn_stream import device_weight
from granite_stripe_route_screen import SIDES,setup,need,expert,gpu_words,digest,dump

CAP=10<<20


def checked(path,pin,n):
    with path.open("rb") as f:v=f.read(n+1)
    need(len(v)<=n and sha256(v).hexdigest()==pin,"unexpected physical input")
    return v


@torch.inference_mode()
def run(bank,out,arm,pins):
    setup()
    cg=Path("/sys/fs/cgroup")/Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
    need(int((cg/"memory.max").read_text())==4<<30 and int((cg/"memory.swap.max").read_text())==0,
         "WSL scope is not 4 GiB / no swap")
    torch.cuda.set_per_process_memory_fraction((1<<30)/torch.cuda.get_device_properties(0).total_memory)
    index=checked(out/"index.bin",pins[0],65536);need(len(index)==65536,"incomplete index")
    points=json.loads(checked(out/"points.json",pins[1],100000))
    choices=checked(out/"choices.bin",pins[2],64) if arm=="C" else None
    if choices is not None:need(len(choices)==64 and all(x.bit_count()==4 for x in choices),"bad policy")
    need([(x["panel"],x["t"]) for x in points]==[("A",32),("A",63),("B",32),("B",63)],"workload")
    cache=OrderedDict();live=peak=0;cases=[]
    for pt in points:
        if pt["t"]==32:cache.clear();live=0
        x=gpu_words(np.array(pt["x"],dtype="<u2"))[None]
        gate=gpu_words(np.array(pt["g"],dtype="<u2"))
        ids=pt["ids"];need(len(ids)==len(set(ids))==8 and all(0<=e<32 for e in ids),"bad routes")
        outs=[];events=[]
        for rank,e in enumerate(ids):
            weights=[]
            for side,(part,cols) in enumerate(SIDES):
                name=name_for(0,e,part)
                selected=rows_for(arm,rank,[r for r in range(8) if choices and choices[e*2+side]&(1<<r)])
                parts=[[] for _ in range(8)]
                for s in range(4):
                    requested=selected if s==3 else range(8)
                    missing=[];staged={}
                    for r in requested:
                        key=(e,side,s,r)
                        if key in cache:
                            staged[r]=cache[key];cache.move_to_end(key)
                        else:missing.append(r)
                    def pin(r):
                        off=(((e*2+side)*8+r)*4+s)*32
                        return index[off:off+32]
                    blobs,io=fetch(bank/f"{name}.{s}",cols,s,missing,[pin(r) for r in range(8)])
                    copied=0
                    for r,blob in blobs.items():
                        n=len(blob)
                        while live+n>CAP:live-=cache.popitem(last=False)[1].numel()
                        v=torch.from_numpy(np.frombuffer(blob,np.uint8).copy()).cuda()
                        staged[r]=cache[e,side,s,r]=v;live+=n;copied+=n;peak=max(peak,live)
                    for r in requested:parts[r].append(staged[r])
                    events.append([e,side,s,list(requested),missing,io,copied])
                weight=torch.cat([device_weight(torch.cat(v)[None],128,cols,len(v))[0] for v in parts])
                weights.append(weight)
            outs.append(expert(x,weights))
        result=(torch.cat(outs).double()*gate.double()[:,None]).sum(0)
        cases.append(dict(panel=pt["panel"],t=pt["t"],events=events,output=digest(result)))
    return dict(arm=arm,cases=cases,cache_peak=peak,gpu_cap=1<<30,host_cap=4<<30,
                gpu_reserved_peak=torch.cuda.max_memory_reserved(),host_peak=int((cg/"memory.peak").read_text()),
                control_bytes=len(index)+(len(choices) if choices else 0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("bank",type=Path);p.add_argument("out",type=Path)
    p.add_argument("arm",choices=list("ABC"));p.add_argument("pins",nargs=3)
    a=p.parse_args();dump(a.out/("live-"+a.arm+".json"),run(a.bank,a.out,a.arm,a.pins))
