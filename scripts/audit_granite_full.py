"""Audit fixed token-only Granite execution against a previously sealed full-model reference."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_granite_control import read,require
from granite_read_floor import REFERENCE
from harpq.granite_full import exact_rows,qualify_pair
from harpq.granite_native import check_routing
from harpq.granite_rtn_wire import projection_bill
from harpq.integrity import sha256_file


def audit(d, reference, pin, reset_pin=None):
    ref=read(reference,reset_pin or REFERENCE);r=read(d/"period.json",pin)
    policy="reset" if reset_pin else None
    require(r.get("policy")==policy and (not reset_pin or ref.get("policy")==policy),"unexpected worker policy")
    require(r["rc"]==r["swap"]==0 and 0<r["peak"]<=r["host_cap"]==384<<20 and
            [[int(t) for t in line.split()] for line in r["inputs"]]==ref["inputs"] and
            all(sha256_file(d/f)==r[k] for f,k in (("scores.bin","scores"),("native.log","log"),
                                                    ("io.txt","io"),("routes.bin","routes"))),"unqualified receipt")
    events=dict(line.split() for line in r["events"].splitlines())
    require(events["oom"]==events["oom_kill"]=="0","host limit exceeded")
    log=(d/"native.log").read_text().splitlines()
    require(log.count("GXPROBE 335544320 209715200 2")==1,"allocation guard not witnessed")
    def numbers(tag):
        (row,)=[line.split()[1:] for line in log if line.startswith(tag+" ")]
        return list(map(int,row))
    cap,peak,rt,vmm,managed,denied=numbers("GXBUDGET")
    require(cap==320<<20 and 0<peak<=rt<=cap and vmm==managed==denied==0,"engine limit")
    expected=np.asarray([w["ordered"] for w in ref["witness"]]).reshape(336,8)
    routes=np.fromfile(d/"routes.bin","<i4").reshape(336,8)
    sets=check_routing(expected,routes);ordered=(expected==routes).all(1)
    hashes=[h for w in ref["witness"] for h in w["logits"]]
    exact=exact_rows(np.fromfile(d/"scores.bin","<f4").reshape(14,49152),hashes)
    io=np.loadtxt(d/"io.txt",dtype=np.int64).reshape(336,2,8,7)
    for t,(row,record) in enumerate(zip(routes.tolist(),io,strict=True)):
        for p,part in enumerate(("input","output")):
            for i,e in enumerate(sorted(row)):
                depth=4 if e in row[:2] and (not reset_pin or t//24%7==0) else 3
                require(record[p,i].tolist()==[t%24,e,p,depth,depth,*projection_bill(part,depth)],"unexpected read")
    per_token=io[:,:,:,5].reshape(14,-1).sum(axis=1)
    kernel,=numbers("GNREAD")
    expected_bytes=np.full(14,291<<20)
    extra={}
    if reset_pin:
        expected_bytes[np.arange(14)%7!=0]=270<<20
        steps=[list(map(int,line.split()[1:])) for line in log if line.startswith("GNSTEP ")]
        require(len(steps)==14 and all((q,p)==divmod(i,7) and n>=per_token[i]
                for i,(q,p,n) in enumerate(steps)) and sum(s[2] for s in steps)<=kernel,"unwitnessed step")
        extra=dict(kernel_bytes_per_token=[s[2] for s in steps],reset_reference=reset_pin)
    require(np.array_equal(per_token,expected_bytes) and kernel>=int(per_token.sum()),"unwitnessed expert reads")
    return dict(**extra,period=pin,exe=r["exe"],scores=r["scores"],routes=r["routes"],io=r["io"],
                host_peak=r["peak"],engine_peak=peak,group=r["group"],debug=r["debug"],
                exact_logits=exact,ordered_routes=int(sum(ordered)),precision_sets=int(sum(sets)),
                first_route_difference=next((i for i,v in enumerate(ordered) if not v),None),
                expert_fetches=336*2*8,file_bytes_per_token=per_token.tolist(),kernel_bytes=kernel,
                pass_full=bool(all(exact) and ordered.all() and not r["debug"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("d",type=Path);p.add_argument("reference",type=Path)
    p.add_argument("pin");p.add_argument("--pair",nargs=2,metavar=("OTHER_DIR","OTHER_PIN"))
    p.add_argument("--reset-reference-sha")
    a=p.parse_args();report=audit(a.d,a.reference,a.pin,a.reset_reference_sha)
    if a.pair:
        other=audit(Path(a.pair[0]),a.reference,a.pair[1],a.reset_reference_sha);qualify_pair(report,other)
        report=dict(pass_pair=True,workers=[report,other])
    print(json.dumps(report,sort_keys=True))
