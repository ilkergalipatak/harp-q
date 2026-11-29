"""Outcome-blind preparation of disjoint training panels for the single-direction study."""
import argparse
from pathlib import Path
from freeze_k_fill import freeze,FIRST,SECOND,THIRD,FOURTH
from audit_k_fill import SEAL as FIFTH

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('train','tokenizer','out'):p.add_argument(k,type=Path)
    p.add_argument('prior',nargs=5,type=Path)
    freeze(p.parse_args(),(FIRST,SECOND,THIRD,FOURTH,FIFTH),(620331,620332))
