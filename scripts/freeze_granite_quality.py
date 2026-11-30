from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from harpq.integrity import sha256_file
from harpq.mistral_mixed import TEST_SHA,TRAIN_SHA
from harpq.marian_assets import verify_asset
from harpq.publication_assets import GRANITE


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--dev",action="store_true")
    p.add_argument("--previous",type=Path)
    for k in ("tokenizer","test","out"):p.add_argument(k,type=Path)
    a=p.parse_args()
    for name,spec in GRANITE[2].items():
        if not name.endswith(".safetensors"):verify_asset(a.tokenizer/name,*spec)
    count,seed,pin=(64,620415,TRAIN_SHA) if a.dev else (128,620413,TEST_SHA)
    if sha256_file(a.test)!=pin:raise ValueError("wrong official corpus split")
    tok=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True,trust_remote_code=False)
    text="\n\n".join(pq.read_table(a.test,columns=["text"])["text"].to_pylist())
    ids=tok.encode(text,add_special_tokens=False,truncation=False)
    old=[];seen=set()
    def grams(row):return {tuple(row[i:i+12]) for i in range(len(row)-11)}
    if a.previous:
        if not a.dev or sha256_file(a.previous)!="c1134881bcd0126ae7536b73e1fabe0c9259553a6fa00468040901b011b0670c":
            raise ValueError("wrong previous development panel")
        prev=json.loads(a.previous.read_bytes());old=prev["starts"]
        for row in prev["rows"]:seen.update(grams(row))
        seed=620416
    rng=np.random.default_rng(seed);n=len(ids);starts=[]
    for i in range(count):
        for _ in range(1000):
            s=int(rng.integers(i*n//count+64,(i+1)*n//count-64-65+1))
            if a.previous:
                g=grams(ids[s:s+65])
                if any(abs(s-t)<129 for t in old) or not seen.isdisjoint(g):continue
                seen.update(g)
            starts.append(s);break
        else:raise ValueError("cannot fill frozen stratum")
    rows=[ids[i:i+65] for i in starts]
    if min(np.diff(starts))<193 or len(set(map(tuple,rows)))!=count:raise ValueError("overlap/duplicate")
    with a.out.open("x") as f:
        json.dump(dict(sha=pin,revision=GRANITE[1],seed=seed,starts=starts,rows=rows),f,sort_keys=True)
    print(sha256_file(a.out),n,len(rows)*64)
