"""Independent warm-clock and allocation audit for both engines, including raw clock logs."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import read,require,GPU
from audit_granite_selected import data
from granite_external_clock import EXE,FIXED,PARITY,PERIODS
from granite_external_run import INPUTS,RECORD,GGUF
from harpq.granite_gguf import budget_record
from harpq.granite_progressive import quality_delta
from harpq.integrity import sha256_file

HARP="f221c3b31319dd45b100f64df872b88972c2281837177e31b18e2fd33ee916d1"


def audit(root,pin,pins):
    pr=root.parent.parent
    require(read(root/"parity.json",PARITY)["pass_all"],"no cross-engine parity")
    admission=read(root/"admission.json",pin)
    require((admission["exe"],admission["gguf"],admission["parity"])==(EXE,GGUF,PARITY),"unsealed admission")
    for n in (4,25):
        d=root/f"probe{n}";rc=int((d/"exit.txt").read_text());log=(d/"run.log").read_text()
        require(budget_record(log,n==4)==admission["probe"][str(n)] and rc==(0 if n==4 else 3),"wrong cap control")
        if n==4:require(sha256_file(d/"fixed.bin")==FIXED,"capped parity")
        else:require((d/"fixed.bin").stat().st_size==0 and "failed to allocate CUDA0 buffer" in log,"wrong rejection")
    reference=read(pr/"rtn-cache-v1/frequency4/result.json",HARP)
    times={arm:[] for arm in PERIODS};host={arm:[] for arm in PERIODS};device={arm:[] for arm in PERIODS}
    for i,(arm,p) in enumerate(zip(PERIODS,pins,strict=True)):
        d=root/f"t{i}";r=read(d/"period.json",p)
        require((r["arm"],r["phase"],r["inputs"],r["admission"],r["gpu"],r["host_cap"])==
                (arm,i,INPUTS,pin,GPU,6<<30) and 0<r["host_peak"]<=6<<30,"worker envelope")
        if arm=="external":
            require(sha256_file(d/"fixed.bin")==r["fixed"]==FIXED and sha256_file(d/"clock.log")==r["log"] and r["exe"]==EXE,"external score/log pin")
            log=(d/"clock.log").read_text();b=budget_record(log,True)
            require(b==r["budget"] and "offloaded 4/25 layers to GPU" in log,"external placement")
            entries=[list(map(int,s.split()[1:])) for s in log.splitlines() if s.startswith("GXCLOCK ")]
            ns=np.asarray(r["ns"])
            require(ns.shape==(4,2,7) and len(entries)==56 and
                    sorted(entries)==[[j,q,k,ns[j,q,k]] for j in range(4) for q in range(2) for k in range(7)],"clock log mismatch")
            peak=b["peak"]
        else:
            v=read(d/"result.json",r["harp"]);probe=r["probe"]
            require(all(v[k]==reference[k] for k in ("inputs","gpu","slots","manifest","witness","cell","shared","host_staging")) and
                    probe["limit"]==640<<20 and probe["free_before"]>3<<30 and probe["probe_bytes"]==[1<<20,641<<20] and
                    v["period"]==(2 if i==1 else 3),"HARP changed under budget")
            require(len(v["memory"])==10 and all(0<m["peak_cuda"]<=m["peak_reserved"]<=640<<20 for m in v["memory"]),"bad HARP memory")
            ns=np.asarray(v["ns"]);peak=max(m["peak_reserved"] for m in v["memory"])
        require(ns.shape==(4,2,7) and np.issubdtype(ns.dtype,np.integer) and ns.min()>0,"invalid duration")
        times[arm].append(ns/1e6);host[arm].append(r["host_peak"]);device[arm].append(peak)
    cells=[]
    for q in (0,1):
        cell={}
        for name,mat in times.items():
            t=np.asarray(mat)[:,:,q,4:]
            cell[name]=dict(mean_ms=float(t.mean()),p95_ms=float(np.quantile(t,.95)),period_means=t.mean((1,2)).tolist(),n=t.size)
        cell["harp_over_external"]={k:cell["harp"][k]/cell["external"][k] for k in ("mean_ms","p95_ms")}
        cells.append(cell)
    supplemental={}
    for tag,h in (("A","db5e1c0957be15aac6cf34b4c188a60196ccd0a8dc639eaac46b48cf507ac0c6"),
                  ("B","c6a2f41f0437a2eded4b987a1ff54c7362f0f1997c4c2579435a84a108353d57")):
        d=pr/"rtn-mixed-v1"/("dynamic-"+tag);r=read(d/"result.json",h)
        with data(d/"quality.npz",r["quality"]) as f:a=f["loss"]
        external=read(root/"l4/result.json","557d46a2132799574d4d640480b26aa42e777e4908168e1c159e6cc9f913588a")
        path=root/"l4"/(tag+".bin");require(sha256_file(path)==external[tag],"external losses")
        supplemental[tag]=quality_delta(a,np.fromfile(path,RECORD)["loss"].reshape(64,64),64)
    return dict(pins=pins,admission=pin,cells=cells,host_peak=host,engine_charge_peak=device,
                harp_speed_pass=all(v<=.9 for c in cells for v in c["harp_over_external"].values()),
                supplemental_harp_vs_external_dev=supplemental)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("admission");p.add_argument("pins",nargs=4)
    a=p.parse_args();print(json.dumps(audit(a.root,a.admission,a.pins),allow_nan=False,sort_keys=True))
