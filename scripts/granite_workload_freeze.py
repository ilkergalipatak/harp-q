"""Local tokenizer only. No model load, fit, score or route access is needed."""
import argparse
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from audit_granite_control import read,require
from budget_scope import save
from granite_external_run import INPUTS
from harpq.granite_past import PAST_PINS
from harpq.granite_workload import choose,history_exclusions
from harpq.lazy_experts import bound_bytes
from harpq.integrity import sha256_file
from harpq.marian_assets import verify_asset
from harpq.mistral_mixed import TRAIN_SHA
from harpq.publication_assets import GRANITE

SHORT_ID_PINS=("439c621971dd6af8cd3e638652471c03fec567a5d67d806f206d151871680908",
               "c3a0421bb8977c6788ad14ad9bbe009cec8b16c64fce9ca225744a11477ac0f6")
LONG_ID_PINS=("605f4e2732d8b56fcf57a6c471f8e0db74c2e16e251f2a0e54151411a234d8b3",
              "d1fca9b64a5452699dbf5d2cb675e0955b11c2e997ffe8209a5706b659ae6ace")

def run(a):
    require(sha256_file(a.train)==TRAIN_SHA,"wrong text")
    for name,spec in GRANITE[2].items():
        if not name.endswith(".safetensors"):verify_asset(a.assets/name,*spec)
    tok=AutoTokenizer.from_pretrained(a.assets,local_files_only=True,trust_remote_code=False)
    text="\n\n".join(pq.read_table(a.train,columns=["text"])["text"].to_pylist())
    ids=tok.encode(text,add_special_tokens=False,truncation=False)
    excluded=list(INPUTS)
    panels={k:read(a.panels/(k+".json"),pin)["rows"] for k,pin in PAST_PINS.items()}
    for rows in panels.values():excluded.extend(rows)
    width,seed=4,620419;extra={}
    if a.context32:
        width,seed=16,620421
        for wave,pin in enumerate(SHORT_ID_PINS):
            p=a.context32/f"ids-{wave}-0.txt";require(sha256_file(p)==pin,"wrong short histories")
            excluded.extend([list(map(int,s.split())) for s in p.read_text().splitlines()])
        extra=dict(width=width,continuations=16,prior=SHORT_ID_PINS,warmups=[r[:16] for r in panels["A"][:2]])
    if a.cert_clock:
        if not a.context32:raise ValueError("both short and long prior histories required")
        for k,pin in enumerate(LONG_ID_PINS):
            excluded.extend(history_exclusions(bound_bytes(a.cert_clock/f"ids-{k}-0.txt",pin,2048)))
        seed=620431;extra["previous_long"]=LONG_ID_PINS
    starts,rows=choose(ids,excluded,set(tok.all_special_ids),width=width,seed=seed)
    save(a.out,dict(source=TRAIN_SHA,revision=GRANITE[1],excluded=PAST_PINS,seed=seed,
                    length=len(ids),starts=starts,prompts=rows,**extra))
    print(sha256_file(a.out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("train","assets","panels","out"):p.add_argument(k,type=Path)
    p.add_argument("--context32",type=Path,metavar="PREVIOUS_ORACLE_DIR")
    p.add_argument("--cert-clock",type=Path,metavar="PREVIOUS_CONTEXT32_ORACLE_DIR")
    run(p.parse_args())
