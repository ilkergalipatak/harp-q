"""Independent native boundary/traffic audit; no torch, GPU or model weights."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import read,require
from granite_read_floor import REFERENCE,MANIFEST
from harpq.granite_native import check_routing,check_routing_controls
from harpq.granite_rtn_wire import projection_bill
from harpq.integrity import sha256_file

CAPTURE="54d872ad9cc14e862508dcfdfea635e358a918ac1fdd002139b860423a3f0436"
REC=np.dtype([(k,t,n) for k,t,n in (("router","<u2",32),("ids","<i4",8),("gates","<u2",8),("up","<u2",8192),
                                      ("act","<u2",4096),("down","<u2",8192),("mix","<u2",1024))])
def f32(bits):
    return (bits.astype("<u4")<<16).view("<f4")

def audit(root,arm,pin):
    d=root/arm;cap=root/"capture";c=read(cap/"capture.json",CAPTURE);r=read(d/"period.json",pin)
    ref=read(root.parent/"rtn-cache-v1/frequency4/result.json",REFERENCE)
    require(c["reference"]==REFERENCE and c["manifest"]==MANIFEST and c["ids"]==ref["inputs"] and
            all(sha256_file(cap/f)==h for f,h in c["files"].items()),"unsealed capture")
    diagnostic=(arm=="cublas-diag")
    host=(1536 if diagnostic else 384)<<20
    require(r["host_cap"]==host and r["swap"]==r["rc"]==0 and 0<r["peak"]<=host and
            all(sha256_file(d/f)==r[k] for f,k in (("scores.bin","scores"),("native.log","log"),("io.txt","io"))),"bad worker")
    log=(d/"native.log").read_text().splitlines()
    probe=[l for l in log if l.startswith("GXPROBE ")];bud=[l for l in log if l.startswith("GXBUDGET ")]
    require(probe==["GXPROBE 335544320 209715200 2"] and len(bud)==1,"failed probes")
    limit,peak,rt,vmm,managed,denied=map(int,bud[0].split()[1:])
    require(limit==320<<20 and 0<peak<=limit and peak<=rt+vmm and managed==denied==0,"model allocation")
    rows=np.fromfile(d/"scores.bin",REC);require(len(rows)==336,"incomplete operator")
    ids=np.asarray([w["ordered"] for w in ref["witness"]]).reshape(-1,8)
    selection=check_routing(ids,rows["ids"])
    io=np.loadtxt(d/"io.txt",dtype="i8").reshape(336,2,8,7)
    bytecount=0
    for t,arr in enumerate(io):
        rank=rows["ids"][t].tolist()
        for p,part in enumerate(("input","output")):
            for k,e in enumerate(sorted(rank)):
                depth=4 if rank.index(e)<2 else 3
                file,body=projection_bill(part,depth)
                require(arr[p,k].tolist()==[t%24,e,p,depth,depth,file,body],"opened unexpected projection")
                bytecount+=file
    direct=None
    if not diagnostic:
        check_routing_controls([list(map(int,l.split()[1:])) for l in log if l.startswith("GNTIE ")])
        v=[int(l.split()[1]) for l in log if l.startswith("GNREAD ")]
        require(len(v)==1 and v[0]>=bytecount,"missing kernel byte witness")
        direct=v[0]
    metrics={}
    with np.load(cap/"oracle.npz",allow_pickle=False) as refdata:
        for k in ("router","gates","up","act","down","mix"):
            a=rows[k].reshape(336,-1);b=refdata[k].reshape(336,-1);require(a.shape==b.shape,"bad oracle")
            x,y=f32(a).astype("f8"),f32(b).astype("f8")
            require(np.isfinite(x).all() and np.isfinite(y).all(),"nonfinite native scores")
            err=np.linalg.norm(x-y,axis=1)/np.maximum(1e-30,np.linalg.norm(y,axis=1))
            metrics[k]=dict(exact_rows=int((a==b).all(1).sum()),values=a.size,unequal=int((a!=b).sum()),
                            max_rel_l2=float(err.max()),median_rel_l2=float(np.median(err)))
    return dict(arm=arm,period=pin,exe=r["exe"],host_peak=r["peak"],engine_peak=peak,
                selections=int(selection.sum()),ordered=int((rows["ids"]==ids).all(1).sum()),metrics=metrics,
                projection_fetches=io.size//7,file_bytes=bytecount,kernel_bytes_during_loop=direct,
                child_block_bytes=r["child_blocks"]*512,
                pass_boundary=bool(not diagnostic and selection.all() and metrics["mix"]["exact_rows"]==336))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("arm");p.add_argument("pin")
    a=p.parse_args();print(json.dumps(audit(a.root,a.arm,a.pin),sort_keys=True,allow_nan=False))
