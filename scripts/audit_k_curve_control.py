"""Untimed llama.cpp incremental score replay and descriptive common-history target losses."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from audit_anchor_wire import read_score_rows
from audit_k_tail import GGUF,GPU,need,npfile,sha256_file,verify_admission
from harpq import mixtral_wsl as wsl
from harpq.anchor_wire import encode_request,score_events
from harpq.k_requests import PANEL,WIRE
from harpq.mistral_quality import token_losses
from launch_k_wire import LONG_WIRE

VERIFIED_LONG="65dc4dde86c887bf1fe4f57c08bc6258a48eefe1d6278d18ba28afbb27dfcdc8"


def check_build(lines,digest,auth_curve):
    need(lines==[WIRE+"  compat-short",LONG_WIRE+"  compat-long",digest+"  verify48"]
         and (not auth_curve or digest==VERIFIED_LONG),"different incremental score verifier")


def shared_loss(scores,row):
    """Next-token labels: first predicted target follows the 16-token prompt."""
    return float(token_losses(scores[None],row[None,16:16+len(scores)]).mean())


def request(root,ids,row,h):
    raw=root/"wire"/f"v0-g2-r{row}-{h}-q4/stream/raw.json";r=json.loads(raw.read_bytes())
    c=score_events(r["launch"],r["events"],encode_request(ids.tolist(),48,h),h)
    return raw,c,ids[:16].tolist()+c["last_inputs"][1:]


def generate(a):
    ids=npfile(a.panel,PANEL);out=a.root/"q4-oracle"
    verified=(a.root/"verify-build.sha256").read_text().splitlines()
    check_build(verified,sha256_file(a.verifier),a.auth_curve)
    need(sha256_file(a.gguf)==GGUF,"different GGUF")
    out.mkdir(mode=0o700);files={}
    with wsl.gpu_lock(GPU):
        wsl.verify_cuda_mask(GPU);idle=wsl.check_idle(GPU)
        for row in ((1,3) if a.auth_curve else (0,2)):
            for h in ("common","own"):
                tag=f"r{row}-{h}";raw,c,seq=request(a.root,ids[row],row,h)
                n=len(c["tokens"]);err=out/(tag+".stderr");fp=out/(tag+".npy")
                with err.open("xb") as f:
                    data=subprocess.check_output([a.verifier,a.gguf,"14","quality-stream32"],
                          input=" ".join(map(str,[n,*seq])).encode("ascii"),stderr=f,timeout=180)
                scores=np.frombuffer(data,"<f4").reshape(n,32000)
                need(np.isfinite(scores).all(),"invalid control scores")
                with fp.open("xb") as f:np.save(f,scores,allow_pickle=False)
                files[tag]=dict(file=sha256_file(fp),raw=sha256_file(raw),stderr=sha256_file(err))
    with (out/"proof.json").open("x") as f:
        json.dump(dict(files=files,gpu=GPU,idle=idle,gguf=GGUF,panel=PANEL,verifier=sha256_file(a.verifier)),f,sort_keys=True)


def audit(a):
    root=a.root;out=root/"q4-oracle";ids=npfile(a.panel,PANEL)
    p=json.loads((out/"proof.json").read_bytes());main=json.loads((root/"audit.json").read_bytes())
    check_build((root/"verify-build.sha256").read_text().splitlines(),p["verifier"],a.auth_curve)
    verify_admission(GPU,p["idle"]);need([p[k] for k in ("gpu","gguf","panel")]==[GPU,GGUF,PANEL],"wrong replay")
    report={}
    for row in ((1,3) if a.auth_curve else (0,2)):
        for h in ("common","own"):
            tag=f"r{row}-{h}";f=p["files"][tag];raw,c,_=request(root,ids[row],row,h);err=out/(tag+".stderr")
            need(sha256_file(err)==f["stderr"] and "offloaded 14/33 layers to GPU" in err.read_text()
                 and sha256_file(raw)==main["records"][f"v0-g2-{tag}-q4"]["raw"]==f["raw"],"changed control input")
            m=read_score_rows(out/(tag+".npy"),f["file"],48);hits=m.argmax(1).tolist()
            need(len(hits)==len(c["tokens"]),"short oracle")
            rec=dict(n=len(hits),changed_choices=sum(u!=v for u,v in zip(hits,c["tokens"])))
            if h=="common":
                path=root/"wire"/f"v0-g2-{tag}-packet/packet/scores.npy"
                s=read_score_rows(path,main["records"][f"v0-g2-{tag}-packet"]["scores"],48)
                need(len(s)==len(m),"different shared workload")
                rec["nll_packet_control"]=[shared_loss(mat,ids[row]) for mat in (s,m)]
                rec["same_prediction"]=int((s.argmax(1)==m.argmax(1)).sum())
            report[tag]=rec
    return dict(curve=sha256_file(root/"audit.json"),oracle=sha256_file(out/"proof.json"),cases=report,
                pass_control=all(v["changed_choices"]==0 for v in report.values()),quality_gate=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    for mode,extra in (("generate",("verifier","gguf")),("audit",())):
        q=sub.add_parser(mode)
        q.add_argument("--auth-curve",action="store_true")
        for n in ("root","panel",*extra):q.add_argument(n,type=Path)
    a=p.parse_args()
    if a.action=="generate":generate(a)
    else:print(json.dumps(audit(a),sort_keys=True,allow_nan=False))
