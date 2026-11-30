"""Archive-only qualification and scoring of the preregistered paired Granite clock."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from audit_granite_pair import PREVIOUS,ledger
from audit_granite_control import read,require
from audit_granite_native_cache import SLOTS,scope
from granite_native_period import feed_history
from granite_self_feed import prompts,verify_choices
from harpq.granite_native_cache import slot_map
from harpq.granite_workload import clock_panel
from harpq.integrity import sha256_file


def sequence(i):
    if type(i) is not int or not 0<=i<4:raise ValueError("expected clock period 0..3")
    return ("extents","paired","paired","extents")[i],((1,0) if i%2 else (0,1))


def orient(i):
    sequence(i)
    return [0,1,*range(9,1,-1)] if i%2 else list(range(10))


def agree(old,new,i):
    require(old.shape==new.shape and old.shape[0]==10 and old.dtype==new.dtype,"unmatched wave")
    require(all(old[j].tobytes()==new[n].tobytes() for n,j in enumerate(orient(i))),"changed request bits")


def view(root,k,i):
    rows=prompts(root,k).splitlines(keepends=True)
    return b"".join(rows[j] for j in orient(i))


def period(root,study,b,i,k,pin,qualified):
    layout,_=sequence(i);pp=f"{b}/w{k}/period.json";final=root/"paired-native-v1"
    old=root/"self-feed-v1" if layout=="extents" else final
    base=old/b/f"w{k}";ref=read(base/"period.json",(ledger(PREVIOUS) if layout=="extents" else qualified)[pp])
    folder=study/b/f"p{i}-{k}";r=read(folder/"period.json",pin)
    exe=qualified[f"{b}/build/native/cuda/harpq_granite_full"];p=view(root,k,i)
    require(r["prompt_sha"]==sha256(p).hexdigest() and r["layout"]==ref["layout"]==layout and
            r["positions"]==32 and r["input_mode"]=="prompt-only-native" and
            r["inputs"]==[ref["inputs"][j] for j in orient(i)],"changed workload or feedback")
    ranks=read(root.parent.parent/"rtn-cache-v1/ranks.json",SLOTS)["frequency"]
    log,_,_=scope(folder,r,slot_map(ranks,True,width=1 if b=="tight" else 2),5,exe,tight=b=="tight")
    history,choices=feed_history(p,log,32,49152)
    require(history.decode().splitlines()==r["inputs"] and sha256(history).hexdigest()==r["history_sha"],
            "invalid runtime history")
    for f,key in (("scores.bin","scores"),("routes.bin","routes"),("io.txt","io"),("native.log","log")):
        require(sha256_file(base/f)==ref[key],"damaged qualification witness")
    for f,dt,shape in (("scores.bin","<f4",(10,32,49152)),("routes.bin","<i4",(10,32,24,8))):
        a=np.memmap(base/f,dt,mode="r").reshape(shape);z=np.memmap(folder/f,dt,mode="r").reshape(shape)
        agree(a,z,i)
        if f=="scores.bin":verify_choices(z,choices)
    def trace(d):return np.loadtxt(d/"io.txt",dtype="i8").reshape(10,32,384,8)
    tr=trace(folder);agree(trace(base),tr,i)
    def rows(lines,tag,n):
        x=np.asarray([list(map(int,v.split()[1:])) for v in lines if v.startswith(tag+" ")]).reshape(10,32,n)
        require(np.array_equal(x[:,:,0],np.broadcast_to(np.arange(10)[:,None],(10,32))) and
                np.array_equal(x[:,:,1],np.broadcast_to(np.arange(32),(10,32))),"misplaced counters")
        return x[:,:,2:]
    oldlog=(base/"native.log").read_text().splitlines()
    ranges=rows(log,"GNRANGE",7);agree(rows(oldlog,"GNRANGE",7),ranges,i)
    cache=rows(log,"GNCACHE",6);agree(rows(oldlog,"GNCACHE",6)[:,:,1:3],cache[:,:,1:3],i)
    require(np.all(cache[:,:,0]>=ranges[:,:,-2]) and np.all(cache[:,:,-1]>0),"invalid clock or OS read bill")
    lo,hi=r["interval_ns"];require(r["group"].startswith("run-") and 0<lo<hi,"bad interval")
    bills=[int(ranges[2:,16:,2].sum()),int(tr[2:,16:,:,5].sum()),int(tr[2:,16:,:,6].sum())]
    return (r["group"],lo,hi),cache[orient(i),16:,-1][2:],bills


def report(root,d,pins,qualified):
    require(set(pins)=={f"{b}/p{i}-{k}/period.json" for b in ("tight","wide") for i in range(4)
                        for k in (0,1)},"incomplete clock")
    groups=set();end=0;out={}
    for b in ("tight","wide"):
        times=[];bills=[]
        for i in range(4):
            waves={};bill=np.zeros(3,"i8")
            for k in sequence(i)[1]:
                (g,start,stop),waves[k],v=period(root,d,b,i,k,pins[f"{b}/p{i}-{k}/period.json"],qualified)
                require(g not in groups and end<=start,"overlap or reused scope");groups.add(g);end=stop;bill+=v
            times.append(np.concatenate([waves[0],waves[1]]));bills.append(bill.tolist())
        require(bills[0]==bills[3] and bills[1]==bills[2] and bills[0][1:]==bills[1][1:]
                and bills[0][0]==2*bills[1][0],"clock changed physical demand")
        cell=clock_panel(times,decode_steps=16);cell["extents"]=cell.pop("zero");cell["paired"]=cell.pop("frequency")
        cell["extent_reads_file_h2d"]=bills[0];cell["paired_reads_file_h2d"]=bills[1]
        out[b]=cell
    return dict(scopes=len(groups),budgets=out,joint_pass=all(x["pass"] for x in out.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    a=p.add_mutually_exclusive_group(required=True);a.add_argument("--views",action="store_true")
    a.add_argument("--qualified-ledger-sha");args=p.parse_args()
    if args.views:
        for rev in (0,1):
            for k in (0,1):
                with (args.out/f"prompts-{k}-{rev}.txt").open("xb") as f:f.write(view(args.root,k,rev))
    else:
        qualified=args.root/"paired-native-v1/receipts.sha256"
        require(sha256_file(qualified)==args.qualified_ledger_sha,"unqualified source")
        print(json.dumps(report(args.root,args.out,ledger(args.out/"receipts.sha256"),ledger(qualified)),
                         sort_keys=True,allow_nan=False))
