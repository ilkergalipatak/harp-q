"""Fetch a single explicitly pinned study source, no datasets library or remote code."""
import argparse
import json
from pathlib import Path
from harpq.publication_assets import GRANITE,WMT,fetch_pinned

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("kind",choices=("granite","wmt"))
    p.add_argument("root",type=Path);p.add_argument("receipt",type=Path);a=p.parse_args()
    result=fetch_pinned(a.root,GRANITE if a.kind=="granite" else WMT)
    with a.receipt.open("x") as f:
        json.dump(dict(result,license="apache-2.0"),f,sort_keys=True)
