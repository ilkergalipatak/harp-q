"""Replay real direct-read scopes; no clocks accepted before complete numerical admission."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from audit_granite_cert import CERT,PASS
from audit_granite_native_cache import scope
from audit_granite_pair import ledger,read,require,SLOTS,slot_map
from granite_self_feed import feed_history,prompts,verify_choices
from harpq.granite_phases import rows
from harpq.granite_read_ahead import admit_repeat,compare,expected_staged
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission
from run_granite_ahead import EXE,GPU,jobs

ORIGINAL="c52befb6f6ee1f03a311445d509abbf2d09707c3ecfef761a0bbb2dfb3c562e4"
def pilot_end(ctx,pilot_pin):
    base=ctx/"selected-read-ahead-v1";p=read(base/"final.json",pilot_pin)
    require(p==audit(ctx,base,p["ledger"],p["qualification"]),"primary pilot replay")
    admit_repeat(p["passes"],prompts(ctx,0).splitlines(),prompts(ctx,1).splitlines())
    return p["last"]

def audit(ctx,d,pin,qpin=None,*,pilot_pin=None):
    old=ctx/"frame-cert-v1";refs=read(old/"verified.json",ORIGINAL)["workers"];clock=qpin is not None
    wave=int(pilot_pin is not None)
    require(all((d/f"control-{a}-v2.log").read_text()==PASS for a in ("serial","ahead")),"corruption controls")
    f=d/("clock.sha256" if clock else "qualification.sha256");require(sha256_file(f)==pin,"cohort ledger")
    seals=ledger(f);workers={};times={b:[] for b in EXE};groups=set();end=pilot_end(ctx,pilot_pin) if wave else 0;keys=set()
    if clock:
        q=read(d/"qualification.json",qpin);require(q==audit(ctx,d,q["ledger"],pilot_pin=pilot_pin),"invalid qualification")
        end=q["last"];groups.update(v["group"] for v in q["workers"].values())
    original={};ranks=read(ctx.parent.parent/"rtn-cache-v1/ranks.json",SLOTS)["frequency"]
    for b in EXE:
        prior=refs[f"{b}/w{wave}"];base=old/b/f"w{wave}";r=read(base/"period.json",prior["period"])
        for name,key in (("io.txt","io"),("routes.bin","routes"),("native.log","log")):
            require(sha256_file(base/name)==r[key],"wrong physical control")
        raw=np.loadtxt(base/"io.txt",dtype="i8").reshape(10,32,24,8,2,8)
        order=np.fromfile(base/"routes.bin","<i4").reshape(10,32,24,8)
        log=(base/"native.log").read_text().splitlines()
        table=slot_map(ranks,True,width=1 if b=="tight" else 2)
        original[b]=(prior,r,table,expected_staged(raw,order),rows(log,"GNRANGE",5),rows(log,"GNCACHE",4))
    for b,arm,period in jobs(clock):
        tag=f"{b}/{period}-{arm}";out=d/tag;adm=tag+"-idle.json";rec=tag+"/period.json";keys.update((adm,rec))
        prior,ref,table,eligible,ranges,oldcache=original[b]
        verify_admission(GPU,read(d/adm,seals[adm]));r=read(d/rec,seals[rec]);exe=EXE[b]
        require(sha256_file(d/b/"build/native/cuda/harpq_granite_full")==exe and
                all(r[k]==ref[k] for k in ("scores","routes","io","inputs","history_sha","prompt_sha","positions",
                       "layout","input_mode","map_sha")) and r["frame_certificate_sha256"]==ref["frame_certificate_sha256"]==CERT
                and r.get("read_ahead",False)==(arm=="ahead"),"study path changed")
        log,peak,_=scope(out,r,table,5,exe,tight=b=="tight")
        require(peak==prior["engine_peak"] and r["group"] not in groups and
                json.loads((out/"scope.json").read_text())=={k:r[k] for k in ("group","host_cap","swap","exe")}
                and [s for s in log if s.startswith("GNCERT")]==["GNCERT HQGF0001 1572904"],"invalid scope or device growth")
        lo,hi=r["interval_ns"];require(end<=lo<hi,"chronology");end=hi;groups.add(r["group"])
        full,choices=feed_history(prompts(ctx,wave),log,32,49152)
        require(sha256(full).hexdigest()==r["history_sha"] and full.decode().splitlines()==r["inputs"],"feedback drift")
        verify_choices(np.memmap(out/"scores.bin","<f4","r").reshape(10,32,49152),choices)
        cache=np.array(rows(log,"GNCACHE",4));obs=np.array(rows(log,"GNRANGE",5))
        require(np.array_equal(obs,ranges) and np.array_equal(cache[:,1:3],np.asarray(oldcache)[:,1:3])
                and (cache[:,0]>=obs[:,3]).all(),"open, read, offset, bytes or residency")
        if arm=="ahead":
            stage=np.array(rows(log,"GNAHEAD",2)).reshape(10,32,2)
            require((stage==eligible[...,None]).all() and eligible.min()>0,"not the exact eligible subset")
        else:require(not any(l.startswith("GNAHEAD") for l in log),"serial worker issued async reads")
        ns=cache[:,3].reshape(10,32)[2:,16:];require(ns.min()>0,"invalid wall time")
        times[b].append(ns)
        workers[tag]=dict(group=r["group"],period=seals[rec],host_peak=r["peak"],tracked_gpu=peak,
                          staged_decode=int(eligible[2:,16:].sum()) if arm=="ahead" else 0,
                          decode=prior["decode"],interval=[lo,hi])
    require(set(seals)==keys,"wrong roster")
    result=dict(ledger=pin,workers=workers,last=end,exact=True,control=ORIGINAL)
    if wave:result.update(wave=wave,pilot=pilot_pin)
    if clock:
        v={b:compare(t,b) for b,t in times.items()}
        result.update(qualification=qpin,budgets=v,passes=all(x["passes"] for x in v.values()),external_claim=False)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("context",type=Path);p.add_argument("study",type=Path);p.add_argument("pin");p.add_argument("--qual")
    p.add_argument("--pilot",help="verified primary final SHA, only for disjoint wave 1")
    a=p.parse_args();print(json.dumps(audit(a.context,a.study,a.pin,a.qual,pilot_pin=a.pilot),sort_keys=True,allow_nan=False))
