"""Compare the complete trained stream, paired extent traffic and both enforced budgets."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_granite_native_cache import SLOTS, reference, scope
from audit_granite_pair import ledger,validate_pairs
from audit_granite_workload import CONTEXT32
from audit_marian_bands import GPU,read,require
from granite_native_period import feed_history
from granite_self_feed import verify_choices
from harpq.granite_full import exact_rows
from harpq.granite_full64_ahead import cohort
from harpq.granite_native_cache import slot_map
from harpq.granite_read_ahead import expected_staged
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission

OLD="ef78ce309ea9776cfd54170c2ac09cdeb65d88cebdaa6033a46825f35b5fc336"
CERT="c9ca197ff0466c68a4aaf4d40142b8867a1418017041a9e3b2b89700c9fc76d3"


def confirm_controls(rows,extended,pilot):
    require((len(rows),len(extended),len(pilot))==(10,10,2) and
            rows[:4]==extended[:2]+pilot,"different full-length regression control")


def reference_inputs(d,pins,extended=False):
    indices,prompts=cohort(read(d/"evidence/prompts.json",CONTEXT32),extended);n=len(indices)
    order=read(d/"evidence/ranks.json",SLOTS)["frequency"]
    old=read(d/"evidence/oracle32.json",OLD);o=read(d/"oracle/oracle.json",pins["oracle/oracle.json"])
    data=(d/"input/prompts.txt").read_bytes()
    if extended=="confirmation":
        confirm_controls(o["rows"],read(d/"evidence/oracle64-extended.json",
            "ec822d56ea2b14f5264df509924dffdc5bb1b2e14498f318773acf0c0caa1cf0")["rows"],
            read(d/"evidence/oracle64-pilot.json",
            "34c9a596568f4fa57bc189ad531289aadce596bc155be3bc9b2dac69496213da")["rows"])
    require(data=="".join(" ".join(map(str,row))+"\n" for row in prompts).encode() and
        (o["prompts"],o["policy"],o["panel"],o["old"])==(prompts,"dynamic",CONTEXT32,OLD) and len(o["rows"])==n
        and o["masks"]==sha256(bytes([3])*(2*n*64*24)).hexdigest(),"prompt, oracle or dynamic depth masks")
    for i,w in enumerate(o["rows"]):
        require(w["ids"]==prompts[i]+w["argmax"][15:63] and len(w["argmax"])==len(w["logits"])==64 and
            w["ids"][:32]==old["inputs"][indices[i]] and all(w[k][:32]==old["witness"][indices[i]][k] for k in ("ordered","logits")),
            "old independent prefix or greedy chain changed")
    ref=np.asarray([w["ordered"] for w in o["rows"]])
    require(ref.shape==(n,64,24,8),"reference shape")
    return data,order,o,ref


def validate_compact_pairs(old,raw,obs):
    expect=old.copy()
    for part,cols in enumerate((1024,512)):
        projection=expect[:,:,:,part]
        depth,prior=projection[...,3],projection[...,7]
        require(np.isin(depth,[3,4]).all() and np.isin(prior,[0,1,2]).all()
                and np.array_equal(depth,projection[...,4]),"invalid reference depth or tier")
        projection[...,5]=8*cols*np.where(prior==0,40+(depth-1)*32,(depth-3)*32)
    return validate_pairs(expect,raw,obs,parent_offset=1277952)


def worker(d,b,tag,pins,inputs,*,ahead=False,compact=False):
    data,order,o,ref=inputs;n=len(ref);width=1 if b=="tight" else 2
    directory=d/b/tag;r=read(directory/"period.json",pins[f"{b}/{tag}/period.json"])
    seal=(r.get("compact_catalog_sha256")=="e3dfb953698fa4e9d248fc7c14ffb6e526995ebba515174b5e32a52e8558a63b"
          and "frame_certificate_sha256" not in r) if compact else r.get("frame_certificate_sha256")==CERT
    require(r["positions"]==64 and r["layout"]==("compact" if compact else "paired") and r["input_mode"]=="prompt-only-native"
            and r["prompt_sha"]==pins["input/prompts.txt"] and seal
            and r.get("read_ahead",False)==ahead,"wrong service")
    table=slot_map(order,True,width=width);log,peak,total=scope(directory,r,table,n//2,
        pins[b+"/build/native/cuda/harpq_granite_full"],tight=b=="tight")
    ids,choices=feed_history(data,log,64,49152)
    require(ids.decode().splitlines()==r["inputs"] and sha256(ids).hexdigest()==r["history_sha"],"native stream")
    scores=np.memmap(directory/"scores.bin","<f4",mode="r").reshape(n,64,49152)
    verify_choices(scores,choices)
    exact=np.array([exact_rows(s,w["logits"]) for s,w in zip(scores,o["rows"],strict=True)])
    routes=np.fromfile(directory/"routes.bin","<i4").reshape(ref.shape)
    order_match=np.all(routes==ref,axis=-1)
    history_match=np.array([list(map(int,s.split())) for s in ids.splitlines()])==[w["ids"] for w in o["rows"]]
    argmatch=np.asarray(choices)==[w["argmax"] for w in o["rows"]]
    def rows(tag):
        return np.asarray([list(map(int,line.split()[1:])) for line in log if line.startswith(tag+" ")],dtype="i8")
    steps=rows("GNCACHE").reshape(n,64,6)
    raw=np.loadtxt(directory/"io.txt",dtype="i8").reshape(n,64,24,8,2,8)
    expected=[];owned=[]
    for rout in routes:
        tr,_,sz=reference(dict(ordered=rout),order,np.frombuffer(table,"u1").reshape(24,32),True,width=width,archived=False)
        expected.append(tr);owned.append(sz)
    check=validate_compact_pairs if compact else validate_pairs
    actual=check(np.asarray(expected),raw,rows("GNRANGE").reshape(n,64,7))
    base=258711664+(64-7)*24*2*512*2
    require(np.array_equal(steps[:,:,3:5],owned) and np.all(steps[:,:,2]>=actual[:,:,1]) and
        np.all(steps[:,:,0]==np.arange(n)[:,None]) and np.all(steps[:,:,1]==np.arange(64)) and
        rows("GNREAD").item()>=steps[:,:,2].sum() and peak==base+steps[:,:,3].max() and
        total==base+steps[:,-1,3].sum(),"resident bytes, real KV or OS-read accounting")
    bad=np.argwhere(~exact);badroute=np.argwhere(~order_match)
    summary=dict(exact_scores=int(exact.sum()),ordered_layer_routes=int(order_match.sum()),
        exact_consumed_ids=int(history_match.sum()),exact_argmax=int(argmatch.sum()),
        first_score=None if not bad.size else bad[0].tolist(),first_route=None if not badroute.size else badroute[0].tolist(),
        host_peak=r["peak"],device_peak=peak,reads_file_h2d=actual.sum(axis=(0,1)).tolist())
    if n==10:
        a=rows("GNAHEAD")
        eligible=expected_staged(raw,routes)
        if ahead:
            a=a.reshape(n,64,4)
            require(np.array_equal(a[:,:,:2],steps[:,:,:2]) and (a[:,:,2:]==eligible[:,:,None]).all()
                    and eligible.min()>0,"bad eligible asynchronous reads")
        else:require(not a.size,"asynchronous reads in serial worker")
        require((steps[:,:,5]>0).all(),"invalid wall time")
        summary.update(staged=int(eligible[2:,16:].sum()) if ahead else 0,
                       decode_reads_file_h2d=actual[2:,16:].sum(axis=(0,1)).tolist())
        if compact:
            decode=raw[2:,16:,:,: ,0,:]
            summary["decode_w8_tails_by_gpu_ram"]=[int(((decode[...,3]==4)&(decode[...,7]==tier)).sum()) for tier in (1,2)]
    return summary,r,steps[2:,16:,5]


def audit(d,pin):
    require(sha256_file(d/"workers.sha256")==pin,"worker roster")
    pins=ledger(d/"workers.sha256")
    require(set(pins)=={"oracle/oracle.json","input/prompts.txt",
                *(f"{b}/{f}" for b in ("tight","wide") for f in ("pilot/period.json","build/native/cuda/harpq_granite_full"))},"roster")
    for name,h in pins.items():require(sha256_file(d/name)==h,"changed "+name)
    inputs=reference_inputs(d,pins);result={};groups=set();stop=0
    for b in ("oracle","tight","wide"):verify_admission(GPU,json.loads((d/(b+"-idle.json")).read_text()))
    for b in ("tight","wide"):
        result[b],r,_=worker(d,b,"pilot",pins,inputs)
        start,end=r["interval_ns"]
        require(r["group"] not in groups and stop<=start<end,"reused or overlapping worker")
        groups.add(r["group"]);stop=end
    passed=all((v["exact_scores"],v["ordered_layer_routes"],v["exact_consumed_ids"],v["exact_argmax"])==(128,3072,128,128)
               for v in result.values())
    return dict(passed=passed,position_count=64,prompts=2,continuation_ids=96,workers=result,latency=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("pin")
    a=p.parse_args();print(json.dumps(audit(a.study,a.pin),sort_keys=True,allow_nan=False))
