"""CPU replay of corpus, calibration ablations, actual prefix reads and equal-byte decisions."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import numpy as np
from audit_qlang import read,require,GPU,MANIFEST,GGUF,EXECUTABLE
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from harpq.qlang import PINS as PRIOR,SEAL as PREVIOUS,depth,layout
from harpq.qswap import ARMS,SEAL,PINS,MAP,bill,decision,choose_layers


def audit(root,lang,anchor,pins):
    seal=read(root/"panels/seal.json",SEAL)
    require(seal["excluded_lang"]==PREVIOUS)
    for k,num,seed in (("fit",32,620391),("wiki",64,620392),("play",64,620393)):
        p=seal["panels"][k];require(p["file"]==PINS[k] and p["seed"]==seed and len(set(p["starts"]))==num)
        ids=np.load(BytesIO(bound_bytes(root/"panels"/(k+".npy"),PINS[k],65536)),allow_pickle=False)
        require(ids.shape==(num,65) and ids.dtype==np.int64)
    rows={k:read(root/k/"result.json",h) for k,h in zip(("external","replay","probe","wiki","play"),pins,strict=True)}
    for row in rows.values():
        require(row["gpu"]==GPU);verify_admission(GPU,row["idle"])
    with np.load(BytesIO(bound_bytes(lang/"fit/maps.npz",MAP,2<<20)),allow_pickle=False) as f:
        ps,ss=f["p"],f["s"]
    require(ps.shape==(32,14336) and ss.shape==(32,924))
    for p,s in zip(ps,ss):layout(p,s,14336,924)
    mats=read(anchor/"packs/manifest.json",MANIFEST)["matrices"]
    def record(r,static,k,layers,batch):
        cost=sum(sum(m["size"][:(4 if n.endswith(".down_proj") and int(n.split(".")[2]) in layers
                                      else depth(n,"full"))]) for n,m in mats.items())
        require(r["read"]==cost and r["calls"]==224 and set(r["selections"])==set(map(str,range(32))))
        for i,s in enumerate(ss):
            v=r["selections"][str(i)];require(v["pages"]==k*64*batch and len(bytes.fromhex(v["hash"]))==32)
            if static:require(v["hash"]==sha256(s[:k].tobytes()*(64*batch)).hexdigest())
    for k in ("replay","probe","wiki","play"):
        r=rows[k];require((r["job"],r["manifest"],r["map"],r["panel"])==(k,MANIFEST,MAP,
                    PRIOR["wiki"] if k=="replay" else PINS["fit" if k=="probe" else k]))
    replay=read(lang/"wiki/result.json","8bd06b43b1be2dd08f53c52c9b812924baab7d18e3fefbccd30b2d84454788cf")
    for old,arm in (("dynamic","old"),("static","old_static")):
        r=rows["replay"]["arms"][arm];prev=replay["arms"][old];record(r,old=="static",924,[],64)
        require(r["windows"]==prev["windows"] and r["selections"]==prev["selections"])
    fit=rows["probe"];chosen=choose_layers(fit["control"],fit["probes"])
    require(chosen==fit["layers"] and len(fit["batches"])==9)
    for j,b in enumerate(fit["batches"],-1):
        lanes=[-1]*4 if j<0 else list(range(j*4,j*4+4));require(b["lanes"]==lanes)
        record(b,False,472,lanes,128)
    ext=rows["external"];prior_ext=read(lang/"external/result.json","02e43eaee79e2d586a3ba557d1c23acc9d03468ea3cd2768886122a9f890dd0e")
    gap=float(np.max(np.abs(np.array(ext["results"]["replay"]["windows"])-prior_ext["results"]["replay"]["windows"])))
    require(ext["exe"]==EXECUTABLE and ext["gguf"]==GGUF and ext["ref"]==prior_ext["ref"] and gap<=.002)
    stats={};reads={}
    for key in ("wiki","play"):
        r=rows[key];require(r["fit"]==pins[2] and r["layers"]==chosen and set(r["arms"])==set(ARMS))
        require(ext["results"][key]["panel"]==PINS[key])
        wins=dict(external=ext["results"][key]["windows"])
        for arm,v in r["arms"].items():
            swap=arm in ("swap","static_swap");k,ds=(472,chosen) if swap else (924,[])
            require((v["pages"],v["layers"],v["logical"])==(k,ds,bill(k,len(ds))) and v["logical"]==121110528)
            record(v,"static" in arm,k,ds,64);wins[arm]=v["windows"];reads[arm]=v["read"]
        stats[key]=decision(wins)
    return dict(panels=stats,passed=all(v["passed"] for v in stats.values()),layers=chosen,
                single_layer_train_delta=(np.array(fit["probes"])-fit["control"]).mean(1).tolist(),
                panel_read=reads,logical_per_token=bill(924,0),external_replay=gap)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","lang","anchor"):p.add_argument(k,type=Path)
    p.add_argument("pins",nargs=5);a=p.parse_args()
    print(json.dumps(audit(a.root,a.lang,a.anchor,a.pins),sort_keys=True,allow_nan=False))
