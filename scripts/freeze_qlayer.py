"""Freeze only a new WikiText-train development panel; never read official test IDs."""
import argparse
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from freeze_anchor_allocation import TOKENIZER_FILES,TRAIN_SHA,checked_git_blob
from freeze_k_requests import FIRST,SECOND,THIRD,FOURTH,FIFTH,SIXTH
from harpq import k_requests,qgroup,qlang,qleaf,qpredict,qswap
from harpq.anchor_allocation import stratified
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes


def freeze(a):
    for n,h in TOKENIZER_FILES.items():
        if len(h)==40:checked_git_blob(a.tok/n,h)
        elif sha256_file(a.tok/n)!=h:raise ValueError("tokenizer changed")
    if sha256_file(a.train)!=TRAIN_SHA:raise ValueError("train corpus changed")
    tok=AutoTokenizer.from_pretrained(a.tok,local_files_only=True,trust_remote_code=False)
    text="\n\n".join(pq.read_table(a.train,columns=["text"])["text"].to_pylist())
    ids=np.asarray(tok.encode(text,add_special_tokens=False,truncation=False),dtype="<i8")
    if len(ids)!=2811494:raise ValueError("corpus length")
    blocked=[(i*len(ids)//512-64,i*len(ids)//512+65) for i in range(1,512)]
    seen=[];prior=(FIRST,SECOND,THIRD,FOURTH,FIFTH,SIXTH,qgroup.SEAL,qpredict.PANEL_SEAL,
                   qleaf.SEAL,qlang.SEAL,qswap.SEAL)
    for root,h in zip(a.prior,prior,strict=True):
        data=json.loads(bound_bytes(root/"seal.json",h,65536))
        for k,v in data.get("panels",data).items():
            if k in ("wiki","play"):continue
            spans=v["starts"];path=root/(k+".npy")
            if sha256_file(path)!=v.get("file",v.get("ids")):raise ValueError("prior fit changed")
            rows=np.load(path,allow_pickle=False)
            if not np.array_equal(rows,np.stack([ids[s:s+65] for s in spans])):raise ValueError("prior offset mismatch")
            seen.append(rows);blocked.extend((s,s+65) for s in spans)
    req=json.loads(bound_bytes(a.requests/"seal.json",k_requests.SEAL,65536))
    if req["ids"]!=k_requests.PANEL:raise ValueError("request seal")
    starts=req["sources"]["train"]["starts"];blocked.extend((s,s+65) for s in starts)
    seed=620401
    if a.after_first:
        from audit_qlayer import SEAL,DEV
        first=json.loads(bound_bytes(a.after_first/"seal.json",SEAL,65536))
        if first["panel"]!=DEV or sha256_file(a.after_first/"dev.npy")!=DEV:raise ValueError("prior band screen")
        blocked.extend((s,s+65) for s in first["starts"])
        seen.append(np.load(a.after_first/"dev.npy",allow_pickle=False));seed=620402
    starts,rows=stratified(ids,64,blocked,seen,seed)
    a.out.mkdir(mode=0o700);path=a.out/"dev.npy";np.save(path,rows,allow_pickle=False)
    seal=dict(prior=prior,requests=k_requests.SEAL,excluded=len(blocked),source=TRAIN_SHA,
              starts=starts,panel=sha256_file(path),seed=seed)
    if a.after_first:seal["after_first"]=SEAL
    with (a.out/"seal.json").open("x") as f:json.dump(seal,f,sort_keys=True)
    print(sha256_file(a.out/"seal.json"),seal["panel"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("tok","train","requests","out"):p.add_argument(k,type=Path)
    p.add_argument("prior",nargs=11,type=Path);p.add_argument("--after-first",type=Path);freeze(p.parse_args())
