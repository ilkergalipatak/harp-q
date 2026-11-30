"""Sealed per-prompt comparison; preserve exact failures without scoring them as passes."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_native_cache import SLOTS,scope,reference
from harpq.granite_full import exact_rows
from harpq.granite_native_cache import slot_map
from harpq.granite_rtn_placement import replay
from harpq.integrity import sha256_file

PROMPTS="c4bef186e7f7648989dbe04e73492fd09665d79414686ac928f6481f2a482fd5"
ORACLE="02c22108f4c1efa834eb23be5a32bc266b2d475ced396b55797966631ff2bd67"
EXE="8cc423964bd6510164e0db30a9c0500fb972f908f2c0ca60dda9542cfe454f38"


def wave(root,d,cell,wave,rev,pin,exe=EXE,*,tight=False):
    width=1 if tight else 2
    require(cell in ("zero",f"frequency{width}",f"seeded{width}"),"wrong placement for envelope")
    prompts=read(root/"input/prompts.json",PROMPTS);o=read(root/"oracle/oracle.json",ORACLE)
    require((o["policy"],o["gpu"],o["prompts"])==("dynamic",GPU,PROMPTS) and
            [v[:4] for v in o["inputs"][2:]]==prompts["prompts"],"changed oracle inputs")
    score_path=root/"oracle/scores.f32";require(sha256_file(score_path)==o["scores"],"unsealed dense logits")
    want=np.memmap(score_path,"<f4",mode="r").reshape(18,7,49152)
    r=read(d/"period.json",pin)
    ts=list(range(2+8*wave,10+8*wave));ts=[0,1]+(ts[::-1] if rev else ts)
    rows=[o["inputs"][q] for q in ts]
    require([[int(t) for t in row.split()] for row in r["inputs"]]==rows and
            r["history_sha"]==sha256(("".join(" ".join(map(str,row))+"\n" for row in rows)).encode()).hexdigest(),
            "changed ID stream")
    ranks=read(root.parent.parent/"rtn-cache-v1/ranks.json",SLOTS);order=ranks["seeded" if cell.startswith("seeded") else "frequency"]
    table=slot_map(order,cell!="zero",width=width);log,peak,total=scope(d,r,table,5,exe,tight=tight)
    def logs(tag):return np.array([list(map(int,v.split()[1:])) for v in log if v.startswith(tag+" ")])
    z=np.memmap(d/"scores.bin","<f4",mode="r").reshape(10,7,49152)
    ids=np.fromfile(d/"routes.bin","<i4").reshape(10,7,24,8)
    tr=np.loadtxt(d/"io.txt",dtype=np.int64).reshape(10,7,24,2,8,8)
    s=logs("GNCACHE").reshape(10,7,6)
    reports=[]
    for i,q in enumerate(ts):
        w=o["witness"][q];ref=np.asarray(w["ordered"]);same=(ids[i]==ref).all(-1)
        require(all(exact_rows(want[q],w["logits"])) and np.array_equal(want[q,3:6].argmax(1),rows[i][4:]),"not actual greedy continuation")
        exact=np.array(exact_rows(z[i],w["logits"]));top=(z[i].argmax(1)==want[q].argmax(1))
        trace,per,size=reference(dict(ordered=ids[i]),order,np.frombuffer(table,"u1").reshape(24,32),cell!="zero",archived=False,width=width)
        if tight:
            g=width if cell!="zero" else 0
            forecast=replay(ref[None],order,g,2*g)
            require(per.sum(0).tolist()==[forecast["file"],forecast["h2d"]],"published forecast differs")
        require(np.array_equal(trace,tr[i]) and np.array_equal(size,s[i,:,3:5]) and np.all(s[i,:,0]==i) and
                np.array_equal(s[i,:,1],np.arange(7)) and np.all(s[i,:,2]>=per[:,0]) and np.all(s[i,:,5]>0),
                "actual route, packets, bytes or allocation differ")
        reports.append(dict(id=q,exact_rows=exact.tolist(),ordered=int(same.sum()),set_rows=int((np.sort(ids[i])==np.sort(ref)).all(-1).sum()),
            top1=int(top.sum()),different_scores=int((z[i]!=want[q]).sum()),max_abs=float(np.abs(z[i]-want[q]).max()),
            first_route=next((j.tolist() for j in np.argwhere(~same)),None),file_h2d=per.sum(0).tolist(),
            decode_file_h2d=per[4:].sum(0).tolist(),max_extra=int((s[i,:,2]-per[:,0]).max()),decode_ns=s[i,4:,5].tolist()))
    require(logs("GNREAD").item()>=s[:,:,2].sum() and peak==258711664+s[:,:,3].max() and
            total==258711664+s[:,-1,3].sum(),"memory or read ledger")
    return dict(pin=pin,scope=r["group"],engine_peak=peak,host_peak=r["peak"],scores=r["scores"],routes=r["routes"],
                passed=all(all(v["exact_rows"]) and v["ordered"]==168 for v in reports),rows=reports)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("folder");p.add_argument("cell",choices=("zero","frequency2","seeded2","frequency1","seeded1"))
    p.add_argument("wave",type=int,choices=(0,1));p.add_argument("reverse",type=int,choices=(0,1));p.add_argument("pin")
    p.add_argument("--exe",default=EXE)
    p.add_argument("--tight",action="store_true")
    a=p.parse_args();ref=a.root.parent/"workload16-v1" if a.tight else a.root
    print(json.dumps(wave(ref,a.root/a.folder,a.cell,a.wave,a.reverse,a.pin,a.exe,tight=a.tight),sort_keys=True))
