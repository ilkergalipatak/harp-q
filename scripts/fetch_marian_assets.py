"""Fetch eight allow-listed public files; no auth, alternative checkpoints or dataset."""
from argparse import ArgumentParser
import json
from pathlib import Path
from harpq.marian_assets import FILES,REPO,REVISION
from harpq.publication_assets import fetch_pinned


def fetch(root):
    return dict(fetch_pinned(root,(REPO,REVISION,FILES)),license="cc-by-4.0")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("assets",type=Path);p.add_argument("receipt",type=Path)
    a=p.parse_args();r=fetch(a.assets)
    with a.receipt.open("x") as f:json.dump(r,f,sort_keys=True)
