"""Locate the first divergent component for the two earliest failed measured histories."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import read,require
from harpq.integrity import sha256_file

ORACLE="ef78ce309ea9776cfd54170c2ac09cdeb65d88cebdaa6033a46825f35b5fc336"
FAILED="848c374e157e71c8ec44565c69312e20150df88b4f2e3dff05b379d6940d36e0"
def selected(root):
    r=read(root/"tight/q-stages-0/qualification.json",FAILED)
    require(not r["passed"],"no registered failure")
    fails=sorted((q["exact_rows"].index(False),q["id"]) for q in r["rows"][2:] if not all(q["exact_rows"]))
    require(len(fails)>=2,"expected two failures")
    return [q for _,q in fails[:2]]

def run(root,dense_pin,worker_pin,native_pin):
    old=root/"tight/q-stages-0";d=root/"native-debug";rd=root/"oracle-debug"
    o=read(rd/"oracle.json",ORACLE);sel=selected(root);r=read(d/"period.json",worker_pin)
    require(r["debug"] and r["rc"]==r["swap"]==0 and r["layout"]=="stages" and r["positions"]==32 and
            r["exe"]=="7c98bfbabad5b5d1f93f0eff6fb25b97a3e008154427c8b7f9dc37bc40a4dc89" and
            [list(map(int,v.split())) for v in r["inputs"]]==[o["inputs"][i] for i in sel],"wrong diagnostic histories")
    baseline=read(old/"period.json","e5a9d00cd48d6fdb5416984ca7e7801071713c9db0dc5c943bda224ae187be44")
    for f,key in (("scores.bin","scores"),("routes.bin","routes"),("io.txt","io")):
        require(sha256_file(d/f)==r[key] and sha256_file(old/f)==baseline[key],"worker outputs")
        if key=="io":
            a=np.loadtxt(old/f,"i8").reshape(10,32*384,8);b=np.loadtxt(d/f,"i8").reshape(2,32*384,8)
        else:
            dt="<f4" if key=="scores" else "<i4"
            a=np.memmap(old/f,dt,mode="r").reshape(10,-1);b=np.memmap(d/f,dt,mode="r").reshape(2,-1)
        require(np.array_equal(a[sel],b),"debug rerun did not reproduce original failure")
    for folder,h in ((rd,dense_pin),(d,native_pin)):require(sha256_file(folder/"boundary.bin")==h,"boundary seal")
    a=np.memmap(rd/"boundary.bin","<u2",mode="r").reshape(18,32,24,6,1024)
    b=np.memmap(d/"boundary.bin","<u2",mode="r").reshape(2,32,24,6,1024)
    out=[]
    for i,q in enumerate(sel):
        diff=a[q]!=b[i];t,l,k,c=map(int,np.argwhere(diff)[0])
        out.append(dict(history=q,position=t,layer=l,op=("input","input_norm","context","attention","post_attention","post_attention_norm")[k],
                        channel=c,components=int(diff[t,l,k].sum()),reference_bits=int(a[q,t,l,k,c]),native_bits=int(b[i,t,l,k,c])))
    return dict(first=out,dense_boundary=dense_pin,diagnostic=worker_pin,native_boundary=native_pin,original=FAILED)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    p.add_argument("mode",choices=("ids","audit"));p.add_argument("pins",nargs="*");a=p.parse_args()
    if a.mode=="ids":
        o=read(a.root/"oracle/oracle.json",ORACLE)
        for q in selected(a.root):print(*o["inputs"][q])
    else:print(json.dumps(run(a.root,*a.pins),sort_keys=True))
