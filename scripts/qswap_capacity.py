"""Planning only: paired pilot power and untouched positional capacity without opening new windows."""
import argparse
from math import ceil,log
from pathlib import Path
from statistics import NormalDist
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from audit_qlang import read,require
from freeze_anchor_allocation import historical_ranges,checked_git_blob,TOKENIZER_FILES,TEST_SHA,PLAY
from freeze_k_requests import FIRST,SECOND,THIRD,FOURTH,FIFTH,SIXTH
from harpq import qgroup,qpredict,qleaf,qlang,qswap,k_requests
from harpq.integrity import sha256_file
from qgroup_study import write


def main(a):
    for n,h in TOKENIZER_FILES.items():
        if len(h)==40:checked_git_blob(a.tok/n,h)
        else:require(sha256_file(a.tok/n)==h)
    tok=AutoTokenizer.from_pretrained(a.tok,local_files_only=True,trust_remote_code=False)
    spans=dict(wiki=historical_ranges(a),play=[])
    for root,h in zip(a.prior,(FIRST,SECOND,THIRD,FOURTH,FIFTH,SIXTH,qgroup.SEAL,qpredict.PANEL_SEAL,
                                qleaf.SEAL,qlang.SEAL,qswap.SEAL),strict=True):
        r=read(root/"seal.json",h)
        for k,v in r.get("panels",r).items():
            if k in spans:spans[k].extend((s,s+65) for s in v["starts"])
    req=read(a.requests/"seal.json",k_requests.SEAL)
    spans["play"].extend((s,s+65) for s in req["sources"]["play"]["starts"])
    out={};z=NormalDist().inv_cdf(.95)+NormalDist().inv_cdf(.80)
    ext=read(a.study/"external/result.json","3fac3fe4f4a174871febea19b0196f286387bf884c68c74f0325a2d2b33507df")
    for k,path,pin,score in (("wiki",a.test,TEST_SHA,"64b27f28e08d42697b9123fb0ed112b3190adabec50d916b28f3b3b84b2466d3"),
                              ("play",a.play,PLAY,"b8edae41f372ee3e9223a8b2c821272cc7838a57b4db4ebd80c6bda196b91569")):
        require(sha256_file(path)==pin)
        text=path.read_text() if k=="play" else "\n\n".join(pq.read_table(path,columns=["text"])["text"].to_pylist())
        count=len(tok.encode(text,add_special_tokens=False,truncation=False))
        r=read(a.study/k/"result.json",score)["arms"];power={}
        for metric,ref,margin in (("external",ext["results"][k]["windows"],log(1.01)),("static",r["static_swap"]["windows"],0)):
            pairs=(np.array(r["swap"]["windows"])-ref).reshape(32,2).mean(1)
            distance=margin-float(pairs.mean());sd=float(pairs.std(ddof=1))
            power[metric]=dict(sd=sd,margin_minus_pilot=distance,
                approx_windows_80pct=None if distance<=0 else max(2,2*ceil((z*sd/distance)**2)))
        out[k]=dict(tokens=count,excluded_spans=len(spans[k]),positional_upper=qswap.capacity(count,spans[k]),pilot=power)
    write(a.out,out);print(sha256_file(a.out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("test","play","tok","w4","upper","mlp","e6","replica","requests","study","out"):p.add_argument(k,type=Path)
    p.add_argument("prior",type=Path,nargs=11);main(p.parse_args())
