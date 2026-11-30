"""Replay a hashed WMT measurement witness without torch, the panel or the tokenizer."""
import argparse
import json
from pathlib import Path
from audit_marian_bands import read
from audit_marian_wmt_generate import TEACHER_AUDIT, score_witness

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("witness",type=Path);p.add_argument("pin");p.add_argument("teacher_audit",type=Path)
    a=p.parse_args()
    print(json.dumps(score_witness(read(a.witness,a.pin),read(a.teacher_audit,TEACHER_AUDIT)),
                     sort_keys=True,allow_nan=False))
