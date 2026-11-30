"""Materialize a fixed unseen test panel before any scoring. Offline inputs only."""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from freeze_anchor_allocation import historical_ranges,PLAY,TEST_SHA,TRAIN_SHA,checked_git_blob,TOKENIZER_FILES
from freeze_k_requests import FIRST,SECOND,THIRD,FOURTH,FIFTH,SIXTH
from harpq import k_requests,qgroup,qpredict,qleaf,qlang,qswap
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq import qconfirm
from harpq.qconfirm import freeze_starts,source_intervals
from audit_qlayer import DEV,SEAL
from audit_qlang import read,require


def freeze(a):
    for n,h in TOKENIZER_FILES.items():
        if len(h)==40:checked_git_blob(a.tok/n,h)
        else:require(sha256_file(a.tok/n)==h)
    tok=AutoTokenizer.from_pretrained(a.tok,local_files_only=True,trust_remote_code=False)
    def corpus(path,pin,n):
        require(sha256_file(path)==pin)
        text="\n\n".join(pq.read_table(path,columns=["text"])["text"].to_pylist())
        ids=np.asarray(tok.encode(text,add_special_tokens=False,truncation=False),dtype="<i8")
        require(len(ids)==n);return ids
    test=corpus(a.test,TEST_SHA,334660);train=corpus(a.train,TRAIN_SHA,2811494)
    wk=historical_ranges(a);seen=[train[i*len(train)//512-64:i*len(train)//512+65] for i in range(1,512)]
    second=a.shakespeare is not None
    if second:
        play,first=a.shakespeare
        require(sha256_file(play)==PLAY)
        target=np.asarray(tok.encode(play.read_text(encoding="utf-8"),add_special_tokens=False,truncation=False),dtype="<i8")
        require(len(target)==361972);key="play";blocked=[];seed=620430;source=PLAY
        seen.extend(test[l:h] for l,h in wk)
    else:
        target=test;key="wiki";blocked=wk;seed=620403;source=TEST_SHA
    priors=(FIRST,SECOND,THIRD,FOURTH,FIFTH,SIXTH,qgroup.SEAL,qpredict.PANEL_SEAL,qleaf.SEAL,qlang.SEAL,qswap.SEAL)
    def load_rows(path,h):return np.load(BytesIO(bound_bytes(path,h,1<<20)),allow_pickle=False)
    for folder,h in zip(a.prior,priors,strict=True):
        rec=read(folder/"seal.json",h)
        for k,v in rec.get("panels",rec).items():
            rows=load_rows(folder/(k+".npy"),v.get("file",v.get("ids")));seen.extend(rows)
            if k==key:blocked.extend(source_intervals(target,v["starts"],rows))
    req=read(a.requests/"seal.json",k_requests.SEAL);require(req["ids"]==k_requests.PANEL)
    requests=load_rows(a.requests/"ids.npy",k_requests.PANEL);seen.extend(requests)
    if second:
        require(requests.shape==(4,65) and req["sources"]["play"]["source"]==PLAY)
        blocked.extend(source_intervals(target,req["sources"]["play"]["starts"],requests[2:]))
        require(len(blocked)==514 and len(set(blocked))==514)
        prior=read(first/"seal.json",qconfirm.SEAL)
        require(prior["source"]==TEST_SHA and prior["panel"]==qconfirm.PANEL)
        rows=load_rows(first/"ids.npy",qconfirm.PANEL)
        require(len(source_intervals(test,prior["starts"],rows))==512);seen.extend(rows)
    for folder,seal,panel in ((a.layer/"panels",SEAL,DEV),(a.layer/"micro-panels",
            "9edcb2e4e0bd663e839cc819c7bba6de658046903a9302b2457c0ec4f4be7757",
            "b106bd7447817bd8b756529e4f4aed2b935ff57202f360cfc8d2707d7525bff0")):
        require(read(folder/"seal.json",seal)["panel"]==panel)
        seen.extend(load_rows(folder/"dev.npy",panel))
    starts=freeze_starts(target,blocked,seen,32,16,seed)
    rows=np.stack([target[s:s+65] for s in starts])
    # Independent postcondition checks, including duplicates across chosen rows.
    grams=lambda v:{tuple(map(int,v[j:j+12])) for j in range(len(v)-11)}
    used=set()
    for v in [*seen,*(target[l:h] for l,h in blocked)]:used.update(grams(v))
    for s,v in zip(starts,rows,strict=True):
        require(all(s+129<=lo or s>=hi+64 for lo,hi in blocked))
        g=grams(v);require(used.isdisjoint(g));used.update(g)
    require(min(np.diff(starts))>=129 and rows.shape==(512,65))
    a.out.mkdir(mode=0o700)
    ids=a.out/"ids.npy";np.save(ids,rows,allow_pickle=False)
    chunks=[]
    for i,x in enumerate(np.split(rows,8)):
        path=a.out/f"chunk-{i}.npy";np.save(path,x,allow_pickle=False);chunks.append(sha256_file(path))
    receipt=dict(seed=seed,blocked=len(blocked),prior_rows=len(seen),prior_seals=priors,
                 source=source,panel=sha256_file(ids),starts=starts,chunks=chunks)
    if second:receipt.update(first_source_seal=qconfirm.SEAL,requests_seal=k_requests.SEAL)
    with (a.out/"seal.json").open("x") as f:json.dump(receipt,f,sort_keys=True)
    print(sha256_file(a.out/"seal.json"),receipt["panel"],flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("test","train","tok","w4","upper","mlp","e6","replica","requests","layer","out"):p.add_argument(k,type=Path)
    p.add_argument("prior",nargs=11,type=Path)
    p.add_argument("--shakespeare",nargs=2,type=Path,metavar=("PLAY_TXT","SEALED_WIKI_PANELS"))
    freeze(p.parse_args())
