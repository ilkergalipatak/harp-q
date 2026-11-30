"""Local tokenizer only. No model load, fit, score or route access is needed."""
import argparse
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from audit_granite_control import read,require
from budget_scope import save
from granite_external_run import INPUTS
from harpq.granite_past import PAST_PINS
from harpq.granite_workload import choose
from harpq.integrity import sha256_file
from harpq.marian_assets import verify_asset
from harpq.mistral_mixed import TRAIN_SHA
from harpq.publication_assets import GRANITE


def run(a):
    require(sha256_file(a.train)==TRAIN_SHA,"wrong text")
    for name,spec in GRANITE[2].items():
        if not name.endswith(".safetensors"):verify_asset(a.assets/name,*spec)
    tok=AutoTokenizer.from_pretrained(a.assets,local_files_only=True,trust_remote_code=False)
    text="\n\n".join(pq.read_table(a.train,columns=["text"])["text"].to_pylist())
    ids=tok.encode(text,add_special_tokens=False,truncation=False)
    excluded=list(INPUTS)
    for k,pin in PAST_PINS.items():excluded.extend(read(a.panels/(k+".json"),pin)["rows"])
    starts,rows=choose(ids,excluded,set(tok.all_special_ids))
    save(a.out,dict(source=TRAIN_SHA,revision=GRANITE[1],excluded=PAST_PINS,seed=620419,
                    length=len(ids),starts=starts,prompts=rows))
    print(sha256_file(a.out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("train","assets","panels","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
