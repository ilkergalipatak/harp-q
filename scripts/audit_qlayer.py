"""Rebuild band and extent budgets, static selections and paired loss gates without a GPU."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_qcompact import read,require,verify_admission,GPU,MAP,MANIFEST
from harpq.lazy_experts import bound_bytes
from harpq.qlang import depth
from harpq.qlayer import layer_order,allocation,verdict
from harpq.qswap import PINS,bill

SEAL="74d5c06b3b6b9127e743f01a996849d1e9969feb9fb63e5a0ce3525cdb52c1fc"
DEV="fbe7c9459de1fd7779e6d26e53191e8c33b60aaa69486ba9af0f5560dd9d6460"
ARMS=("dynamic472","staticfocus","spread","focus","staticspread","static472")


def audit(root,swap,lang,anchor,fitpin,outpin):
    seal=read(root/"panels/seal.json",SEAL);require(seal["panel"]==DEV and len(set(seal["starts"]))==64)
    def rows(path,h):return np.load(BytesIO(bound_bytes(path,h,65536)),allow_pickle=False)
    fit=rows(swap/"panels/fit.npy",PINS["fit"]);dev=rows(root/"panels/dev.npy",DEV)
    require(fit.shape==(32,65) and dev.shape==(64,65))
    def grams(panel):return {v[j:j+12].tobytes() for v in panel for j in range(54)}
    require(not grams(fit)&grams(dev))
    mat=read(anchor/"packs/manifest.json",MANIFEST)["matrices"]
    def file_bytes(ds):
        return sum(sum(m["size"][:(ds[int(n.split(".")[2])] if n.endswith(".up_proj") else 4 if
                   n.endswith(".down_proj") and int(n.split(".")[2]) in (1,24,29,30) else depth(n,"full"))])
                   for n,m in mat.items())
    probe=read(root/"probe/result.json",fitpin);out=read(root/"screen/result.json",outpin)
    for job,v,h in (("probe",probe,PINS["fit"]),("screen",out,DEV)):
        require((v["job"],v["gpu"],v["manifest"],v["map"],v["panel"])==(job,GPU,MANIFEST,MAP,h))
        verify_admission(GPU,v["idle"])
    ranks=layer_order(probe["control"],probe["probes"]);require(ranks==probe["order"] and out["fit"]==fitpin)
    require(len(probe["batches"])==9 and len(mat)==224)
    for j,b in enumerate(probe["batches"],-1):
        require(b==dict(arm="probe",calls=224,selections={},dense_file_bytes=file_bytes(
            [3 if j>=0 and i//4==j else 2 for i in range(32)])))
    with np.load(BytesIO(bound_bytes(lang/"fit/maps.npz",MAP,2<<20)),allow_pickle=False) as z:static=z["s"]
    w=out["windows"];require(set(w)==set(ARMS) and [v["arm"] for v in out["batches"]]==list(ARMS))
    for arm,b in zip(ARMS,out["batches"],strict=True):
        kind=arm.removeprefix("static")
        sizes=[472]*32 if arm.endswith("472") else allocation(ranks,kind)
        require(sum(sizes)*4096==59<<20 and bill(472,4)==121110528 and b["calls"]==224 and
                b["dense_file_bytes"]==file_bytes([2+int(k>0) for k in sizes]))
        require(set(b["selections"])=={str(i) for i,k in enumerate(sizes) if k not in (0,3584)})
        for ix,v in b["selections"].items():
            i=int(ix);k=sizes[i];require(v["pages"]==4096*k and len(bytes.fromhex(v["hash"]))==32)
            if not arm.startswith("static"):continue
            if k==472:chosen=static[i,:k]
            else:
                votes=np.zeros(3584);votes[static[i]]=np.arange(924,0,-1)
                if k==768:chosen=[max(range(0,2817,256),key=lambda j:votes[j:j+768].sum())]
                else:chosen=sorted(range(0,3584,256),key=lambda j:-votes[j:j+256].sum())[:k//256]
            require(v["hash"]==sha256(np.asarray(chosen,dtype="<u2").tobytes()*4096).hexdigest())
        require(len(w[arm])==64 and np.all(np.isfinite(w[arm])) and min(w[arm])>=0)
    stats={k:verdict(w[k],w["static"+k],w["dynamic472"]) for k in ("focus","spread")}
    require(stats==out["verdicts"])
    return dict(probe=fitpin,screen=outpin,seal=SEAL,order=ranks,
                nll={k:float(np.mean(v)) for k,v in w.items()},
                ppl={k:round(float(np.exp(np.mean(v))),10) for k,v in w.items()},outcomes=stats)


def audit_micro(root,lang,anchor,outpin):
    seal=read(root/"micro-panels/seal.json","9edcb2e4e0bd663e839cc819c7bba6de658046903a9302b2457c0ec4f4be7757")
    h="b106bd7447817bd8b756529e4f4aed2b935ff57202f360cfc8d2707d7525bff0"
    first=read(root/"panels/seal.json",SEAL)
    require(seal["panel"]==h and seal["after_first"]==SEAL and seal["excluded"]==first["excluded"]+64)
    require(all(abs(s-t)>=129 for s in seal["starts"] for t in first["starts"]))
    r=read(root/"micro/result.json",outpin)
    ids=np.load(BytesIO(bound_bytes(root/"micro-panels/dev.npy",h,65536)),allow_pickle=False)
    counts,w,out=check_micro(r,ids,h,lang,anchor)
    return dict(pin=outpin,panel=h,outcome=out,mean_ranges=counts,
                nll={k:float(np.mean(v)) for k,v in w.items()},ppl={k:round(float(np.exp(np.mean(v))),10) for k,v in w.items()})


def check_micro(r,ids,h,lang,anchor):
    verify_admission(GPU,r["idle"])
    require(ids.shape==(64,65) and (r["panel"],r["gpu"],r["map"],r["manifest"],r["job"])==(h,GPU,MAP,MANIFEST,"micro"))
    mats=read(anchor/"packs/manifest.json",MANIFEST)["matrices"]
    need=sum(sum(m["size"][:(4 if n.endswith(".down_proj") and int(n.split(".")[2]) in
                             (1,24,29,30) else depth(n,"full"))]) for n,m in mats.items())
    with np.load(BytesIO(bound_bytes(lang/"fit/maps.npz",MAP,2<<20)),allow_pickle=False) as z:s=z["s"]
    arms=["staticmicro","dynamic472","micro"];require([b["arm"] for b in r["batches"]]==arms)
    counts={}
    for arm,b in zip(arms,r["batches"],strict=True):
        v=b["selections"];require(set(v)==set(map(str,range(32))) and b["calls"]==224 and b["dense_file_bytes"]==need)
        nr=0
        for i,row in v.items():
            require(row["pages"]==472*4096 and len(bytes.fromhex(row["hash"]))==32)
            if arm=="dynamic472":continue
            require(4096<=row["ranges"]<=59*4096);nr+=row["ranges"]
            if arm=="staticmicro":
                votes=np.zeros(3584);votes[s[int(i)]]=np.arange(924,0,-1)
                ix=sorted(range(448),key=lambda j:-votes[8*j:8*j+8].sum())[:59]
                require(row["hash"]==sha256(np.asarray(ix,dtype="<u2").tobytes()*4096).hexdigest()
                        and row["ranges"]==(1+np.count_nonzero(np.diff(sorted(ix))!=1))*4096)
        if arm!="dynamic472":counts[arm]=nr/4096
    w=r["windows"];require(set(w)==set(arms))
    out=verdict(w["micro"],w["staticmicro"],w["dynamic472"]);require(out==r["verdict"])
    return counts,w,out


def audit_external(root,pin,raw):
    from harpq.anchor_packets import paired_gate
    h="b106bd7447817bd8b756529e4f4aed2b935ff57202f360cfc8d2707d7525bff0"
    m=read(root/"micro/result.json","13bf4ddd370cef0319795264567aac6cd140a38c1f23ca049801c3d72c6f1430")
    d=root/"external";ext=read(d/"result.json",pin)
    ids=np.load(BytesIO(bound_bytes(root/"micro-panels/dev.npy",h,65536)),allow_pickle=False)
    parts=check_external(d,ext,ids,h,raw);require(m["panel"]==h)
    return dict(pin=pin,panel=h,external_nll=float(np.mean(parts)),external_ppl=round(float(np.exp(np.mean(parts))),10),
                micro=paired_gate(m["windows"]["micro"],parts),original=paired_gate(m["windows"]["dynamic472"],parts))


def check_external(d,ext,ids,h,raw,*,layers=33,target_rows=None):
    from harpq.qconfirm import check_placement
    from harpq.anchor_confirmation import EXECUTABLE
    from harpq.integrity import sha256_file
    from harpq.mistral_quality import token_losses
    from score_llama_control import GGUF
    verify_admission(GPU,ext["idle"])
    if target_rows is not None:require(raw and not target_rows)
    check_placement(ext,layers)
    require((ext["panel"],ext["exe"],ext["gguf"],ext["gpu"])==(h,EXECUTABLE,GGUF,GPU))
    parts=[]
    for i,x in enumerate(np.split(ids,2)):
        a=d/str(i);r=read(a/"report.json",ext["parts"][i])
        check_placement(r,layers)
        subset=np.load(BytesIO(bound_bytes(d/(str(i)+".npy"),r["ids"],32768)),allow_pickle=False)
        require(np.array_equal(subset,x) and (r["mode"],r["exe"],r["gguf"])==("q4_k_m",EXECUTABLE,GGUF))
        if raw:
            z=a/"logits.f32";require(z.stat().st_size==32*64*32000*4 and sha256_file(z)==r["logits"]
                    and sha256_file(a/"stderr")==r["stderr"])
            check_placement(r,layers,(a/"stderr").read_text())
            loss=token_losses(np.memmap(z,mode="r",dtype="<f4",shape=(32,64,32000)),subset[:,1:])
            require(np.array_equal(loss.mean(1),r["windows"]))
            if target_rows is not None:target_rows.extend(loss.tolist())
        parts+=r["windows"]
    require(parts==ext["windows"])
    return parts


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("root","swap","lang","anchor"):p.add_argument(k,type=Path)
    p.add_argument("fitpin");p.add_argument("outpin");p.add_argument("--raw",action="store_true")
    phase=p.add_mutually_exclusive_group();phase.add_argument("--micro",action="store_true")
    phase.add_argument("--external",action="store_true");a=p.parse_args()
    value=(audit_external(a.root,a.outpin,a.raw) if a.external else audit_micro(a.root,a.lang,a.anchor,a.outpin) if a.micro else
           audit(a.root,a.swap,a.lang,a.anchor,a.fitpin,a.outpin))
    print(json.dumps(value,sort_keys=True,allow_nan=False))
