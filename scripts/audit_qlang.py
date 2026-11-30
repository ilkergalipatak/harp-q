"""CPU-only evidence replay: panels, historical controls, per-layer plans and NLL gates."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from harpq.anchor_confirmation import EXECUTABLE
from harpq.anchor_packets import paired_gate
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from harpq.qlang import ARMS,PINS,SEAL,depth,compare,layout
from q_gate_stripes import MANIFEST,GPU
from score_llama_control import GGUF


def require(condition):
    if not condition:raise ValueError("language evidence mismatch")


def read(path,pin):
    return json.loads(bound_bytes(path,pin,1<<20))


def audit(study,anchor,external,pins):
    seal=read(study/"panels/seal.json",SEAL)["panels"]
    require(all(s["file"]==PINS[k] for k,s in seal.items()) and set(seal)=={"fit","wiki","play"})
    index=read(anchor/"packs/manifest.json",MANIFEST)["matrices"]
    rows={job:read(study/job/"result.json",h) for job,h in zip(("external","replay","fit","wiki","play"),pins,strict=True)}
    for r in rows.values():
        require(r["gpu"]==GPU);verify_admission(GPU,r["idle"])
    ext=rows["external"];require(ext["exe"]==EXECUTABLE and ext["gguf"]==GGUF)
    ref1="6eee6ae198c2391a83fa9ea110565e1a705611e2be718fdcf0fcc6b6e142bc84"
    ref2="9864b54872a105f73da75e7fa7326394349ddc8aecf2bad37b08fa778e3b5e75"
    def recheck(new,old):
        a,b=(np.asarray(v["windows"]) for v in (new,old))
        require(a.shape==b.shape==(64,))
        return float(np.max(np.abs(a-b)))
    err1=recheck(ext["results"]["replay"],read(external/"external/replay.json",ref1))
    err2=recheck(rows["replay"]["arms"]["w8"],read(anchor/"run1/4.json",ref2))
    require(err1==ext["results"]["replay"]["max_window_error"]<=.002 and ext["ref"]==ref1)
    require(err2==rows["replay"]["max_window_error"]<=1e-5)
    maps=rows["fit"]["maps"]
    with np.load(BytesIO(bound_bytes(study/"fit/maps.npz",maps,2<<20)),allow_pickle=False) as f:
        ps,ss=f["p"],f["s"]
    require(ps.shape==(32,14336) and ss.shape==(32,924))
    for p,s in zip(ps,ss):layout(p,s,14336,924)
    sets={"fit":{"fit"},"replay":{"w8"},"wiki":set(ARMS),"play":set(ARMS)}
    artifact={};stats={}
    for job,arms in sets.items():
        r=rows[job];batch=32 if job=="fit" else 64
        require(r["panel"]==PINS[job] and r["manifest"]==MANIFEST and r["job"]==job and set(r["arms"])==arms)
        wins={}
        for arm,rec in r["arms"].items():
            w=np.array(rec["windows"]);bill=sum(sum(m["size"][:depth(n,arm)]) for n,m in index.items())
            require(w.shape==(batch,) and np.isfinite(w).all() and abs(w.mean()-rec["nll"])<1e-12 and
                    bill==rec["actual_file_bytes"] and rec["calls"]==224)
            wins[arm]=w
            if arm not in ("dynamic","static"):
                require(rec["selections"]=={})
                continue
            require(r["maps"]==maps and set(rec["selections"])==set(map(str,range(32))))
            for i in range(32):
                v=rec["selections"][str(i)];require(v["pages"]==batch*64*924 and len(bytes.fromhex(v["hash"]))==32)
                expected=sha256(ss[i].astype("<u2").tobytes()*(batch*64)).hexdigest()
                require((v["hash"]==expected)==(arm=="static"))
        if job in ("wiki","play"):
            x=ext["results"][job];require(x["panel"]==PINS[job])
            wins["external"]=x["windows"];stats[job]=compare(wins)
            stats[job]["full_minus_external"]=paired_gate(wins["full"],wins["external"])
            artifact={k:v["actual_file_bytes"] for k,v in r["arms"].items()}
    return dict(panels=stats,passed=all(v["passed"] for v in stats.values()),map_sha=maps,
                archive_max_window_error=dict(harp=err2,external=err1),actual_file_bytes_per_panel=artifact,
                selected_logical_residual_bytes_per_token=32*924*4096)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("study","anchor","external"):p.add_argument(k,type=Path)
    p.add_argument("pins",nargs=5);a=p.parse_args()
    print(json.dumps(audit(a.study,a.anchor,a.external,a.pins),sort_keys=True,allow_nan=False))
