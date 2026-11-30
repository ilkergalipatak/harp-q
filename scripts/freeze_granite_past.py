"""Rebuild the old training IDs first; then recover their true eight-token histories."""
import argparse
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from audit_granite_control import read,require
from audit_granite_dev import DEV,GROUP_DEV
from budget_scope import save
from harpq.granite_past import prefix_rows
from harpq.integrity import sha256_file
from harpq.marian_assets import verify_asset
from harpq.mistral_mixed import TRAIN_SHA
from harpq.publication_assets import GRANITE


def run(a):
    require(sha256_file(a.train)==TRAIN_SHA,"not the original training text")
    for name,spec in GRANITE[2].items():
        if not name.endswith(".safetensors"):verify_asset(a.tokenizer/name,*spec)
    tok=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True,trust_remote_code=False)
    text="\n\n".join(pq.read_table(a.train,columns=["text"])["text"].to_pylist())
    ids=tok.encode(text,add_special_tokens=False,truncation=False)
    for label,pin,path in (("A",DEV,a.a),("B",GROUP_DEV,a.b)):
        old=read(path,pin);require(old["sha"]==TRAIN_SHA and len(old["rows"])==64,"wrong panel")
        rows=prefix_rows(ids,old["starts"],old["rows"]);out=a.out/(label+".json")
        save(out,dict(panel=pin,source=TRAIN_SHA,revision=GRANITE[1],prefix=8,rows=rows))
        print(label,sha256_file(out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("train","tokenizer","a","b","out"):p.add_argument(name,type=Path)
    run(p.parse_args())
