"""Replay both ready policies against the sealed independent single-request decoder."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from audit_granite_pair import ledger,read,require
from audit_granite_native_cache import SLOTS
from harpq.granite_live_ready import clock_job,geometry,projection_rows,ticks
from harpq.granite_native_cache import slot_map
from harpq.mixtral_wsl import verify_admission
from run_granite_live_ready import CERT,GPU,MAPS,PANEL,digest

OLD="0556d799177e904b00e31675e76dfd02422b50ac4209bafc0397c8ddee1eadee"

def observe(study,b,arm,seals,period=None,pair_index=None,*,lockstep=False,staggered=False):
    tag=arm if period is None else f"p{period}-{arm}"
    if pair_index:tag=f"h{pair_index}-"+tag
    ctx=study.parent;old=ctx/"cert-clock-v1";key=f"{b}/{tag}"
    cap,_,slotpin=MAPS[b];vr=(288 if b=="tight" else 320)<<20
    panel_prompts=read(old/"panel.json",PANEL)["prompts"]
    if pair_index:
        from harpq.granite_seven import EXE,pair_view
        prompts,wave,first=pair_view(panel_prompts,pair_index)
    else:prompts,wave,first=panel_prompts[:2],0,2
    prior=read(old/"qualification.json",OLD)["workers"][b+f"/qB-{wave}"]
    ref=old/b/f"qB-{wave}";receipt=read(ref/"period.json",prior["period"])
    require(all(digest(ref/name)==receipt[k] for name,k in (("scores.bin","scores"),("routes.bin","routes"))),
            "original qualified arrays changed")
    ref_scores=np.memmap(ref/"scores.bin","<f4",mode="r").reshape(10,32,49152)[first:first+2]
    ref_routes=np.memmap(ref/"routes.bin","<i4",mode="r").reshape(10,32,24,8)[first:first+2]
    if period is not None:
        expected_arm,rev=clock_job(b,period,lockstep=lockstep,staggered=staggered);require(expected_arm==arm,"unregistered service policy")
        if rev:prompts.reverse();ref_scores=ref_scores[::-1];ref_routes=ref_routes[::-1]
    choices=ref_scores.argmax(-1)
    input_sha=hashlib.sha256("".join(" ".join(map(str,r))+"\n" for r in prompts).encode()).hexdigest()
    adm=f"{key}-admission.json";admission=read(study/adm,seals[adm]);verify_admission(GPU,admission["idle"])
    require(admission["prompt_sha"]==input_sha,"wrong prompt identity")
    out=study/key;r=read(out/"scope.json",seals[key+"/scope.json"]);events=dict(x.split() for x in r["events"].splitlines())
    ranks=read(ctx.parent.parent/"rtn-cache-v1/ranks.json",SLOTS)["frequency"]
    table=slot_map(ranks,True,width=1 if b=="tight" else 2)
    require(r["cap"]==cap<<20 and 0<r["peak"]<=r["cap"] and r["rc"]==r["swap"]==0 and
            r["group"].startswith("run-") and all(int(events[k])==0 for k in ("oom","oom_kill","oom_group_kill")) and
            r["cert"]==CERT and hashlib.sha256(table).hexdigest()==r["map"]==slotpin,"wrong scope/artifacts")
    require(set(r["files"])=={"scores.bin","routes.bin","io.txt","native.log"} and
            all(digest(out/name)==v for name,v in r["files"].items()),"modified worker files")
    log=(out/"native.log").read_text().splitlines()
    def rows(label):return [list(map(int,x.split()[1:])) for x in log if x.startswith(label+" ")]
    require(rows("GXPROBE")==[[vr,vr*5//8,2]],"GPU gate")
    ((limit,peak,total,vmm,managed,denied),)=rows("GXBUDGET")
    require(limit==vr and 0<peak<=min(total,limit) and vmm==managed==denied==0,"GPU accounting")
    scores=np.fromfile(out/"scores.bin","<u4").reshape(-1,49152)
    routes=np.fromfile(out/"routes.bin","<i4").reshape(-1,8)
    trace=np.loadtxt(out/"io.txt",dtype="i8") if period is None else None
    billed=rows("GNBILL")
    schedule=list(ticks(choices,arm));lane_events=rows("GNLANE");step_events=rows("GNLIVE")
    if period is None:require(not billed,"clock worker in qualification")
    else:require((out/"io.txt").stat().st_size==0 and len(billed)==len(schedule),"not a compact clock")
    require(len(step_events)==len(schedule),"incomplete process I/O")
    seen=set();offset=sample=0;slots=np.frombuffer(table,"u1").reshape(24,32)
    unit=sum(geometry(p,0,3)[2] for p in (0,1));bill=[0]*4;shared=mixed=0;emitted=[0,0];last=0;stamps=[[],[]]
    for t,lanes in enumerate(schedule):
        lines=[]
        for l in range(24):
            ranks={j:ref_routes[j,pos,l].tolist() for j,pos in lanes}
            lines.extend(projection_rows(t,l,ranks,slots,seen,separate=arm=="separate"))
        expected=np.array(lines,dtype="i8")
        if trace is not None:
            require(np.array_equal(trace[offset:offset+len(lines)],expected),f"expert/depth/transfer mismatch step {t}")
        offset+=len(lines)
        pairs=expected[::2];mask=(pairs[:,4]>0)&(pairs[:,5]>0)
        shared+=int(mask.sum());mixed+=int((mask&(pairs[:,4]!=pairs[:,5])).sum())
        size=int(expected[:,8].sum());copies=int(expected[:,9].sum());calls=int((pairs[:,8]>0).sum())
        if period is not None:require(billed[t]==[t,copies],"incorrect native H2D")
        off=sum(geometry(0,int(tier),int(d))[0]+geometry(1,int(tier),int(d))[0]
                for d,tier,n in pairs[:,[6,7,8]] if n)
        st,live,opens,reads,file,ofs,guest,gpu,ram=step_events[t]
        require([st,live,opens,reads,file,ofs]==[t,sum(1<<j for j,_ in lanes),calls,calls,size,off] and
                guest>=size and [gpu,ram]==[unit*sum(slots[l,e]==k for l,e in seen) for k in (1,2)],
                f"physical read or cache mismatch step {t}")
        for k,n in enumerate((calls,size,copies,guest)):bill[k]+=n
        count=len(lanes)
        actual=routes[sample*24:(sample+count)*24].reshape(24,count,8)
        for idx,(j,pos) in enumerate(lanes):
            pred=int(choices[j,pos]);use=prompts[j][pos] if pos<16 else int(choices[j,pos-1])
            require(lane_events[sample+idx][:5]==[t,j,pos,use,pred] and
                    np.array_equal(actual[:,idx],ref_routes[j,pos]) and
                    np.array_equal(scores[sample+idx],ref_scores[j,pos].view("<u4")),f"numerical divergence {j}:{pos}")
            stamp=lane_events[sample+idx][5];require(stamp>last,"out of order lane");last=stamp
            emitted[j]+=int(pos>=15)
            if pos>=15:stamps[j].append(stamp)
        sample+=count
    require(len(scores)==len(lane_events)==sample and len(routes)==24*sample and
            (trace is None or len(trace)==offset),"trailing data")
    result=dict(exe=r["exe"],group=r["group"],host_peak=r["peak"],device_peak=peak,positions=sample,
                emitted=emitted,shared=shared,mixed=mixed,reads_file_h2d_guest=bill)
    if pair_index or lockstep or staggered:
        require((not pair_index or r["exe"]==EXE[b]) and 0<r["interval"][0]<r["interval"][1],"unenrolled scope")
        result["interval"]=r["interval"]
    if period is not None:result.update(timing=dict(makespan_ns=last,ttft_ns=[v[0] for v in stamps],
            completion_ns=[v[-1] for v in stamps],itl_ns=[[y-x for x,y in zip(v,v[1:])] for v in stamps]))
    return result

def audit(study,pin,*,lockstep=False):
    require(digest(study/"receipts.sha256")==pin,"incorrect ledger")
    seals=ledger(study/"receipts.sha256")
    control="separate" if lockstep else "serial"
    require(set(seals)=={b+"/"+a+suffix for b in MAPS for a in (control,"paired")
                         for suffix in ("-admission.json","/scope.json")},"incomplete scope roster")
    workers={b+"/"+a:observe(study,b,a,seals,lockstep=lockstep) for b in MAPS for a in (control,"paired")}
    require(len({r["group"] for r in workers.values()})==4 and
            all(workers[b+"/"+control]["exe"]==workers[b+"/paired"]["exe"] for b in MAPS),"worker identity")
    return dict(prior=OLD,panel=PANEL,ledger=pin,workers=workers,exact=True,speed_claim=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("pin")
    p.add_argument("--lockstep",action="store_true")
    args=p.parse_args();print(json.dumps(audit(args.study,args.pin,lockstep=args.lockstep),sort_keys=True))
