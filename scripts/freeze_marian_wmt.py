"""Freeze official WMT IDs before scoring any target."""
import argparse
import json
from pathlib import Path
import sys
from harpq.publication_assets import WMT
from harpq.marian_assets import verify_asset
from harpq.integrity import sha256_file
from harpq.wmt_panel import select

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("wmt","assets","spm","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args();sys.path.append(str(a.spm))
    from transformers import MarianTokenizer
    from harpq.marian_assets import FILES
    for k,v in FILES.items():
        if k!="pytorch_model.bin":
            verify_asset(a.assets/k,*v)
    src_sha=verify_asset(a.wmt,*WMT[2]["en-de_DE.jsonl"])
    tok=MarianTokenizer.from_pretrained(a.assets,local_files_only=True)
    def encode(s,target):
        ids=(tok(text_target=s) if target else tok(s)).input_ids
        if ids[-1]!=tok.eos_token_id:
            raise ValueError("missing EOS")
        return ids
    panel,counts=select([json.loads(line) for line in a.wmt.read_text().splitlines()],encode)
    with a.out.open("x") as f:
        json.dump(dict(source=src_sha,revision=WMT[1],rows=panel,counts=counts),f,sort_keys=True,ensure_ascii=False)
    print(sha256_file(a.out),counts,"docs",len({r["doc"] for r in panel}),
          "targets",sum(len(r["tgt"]) for r in panel))
