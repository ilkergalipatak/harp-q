"""Replay the published 64-row physical design on the *same* MC1 and Q4 score records."""
import argparse
import json
from pathlib import Path

from audit_down_cell_external import references, report
from audit_down_cell_fused import QUALITY
from audit_micro_teacher import ledger, read, require
from harpq.down_generation import cohort_forecast
from harpq.physical_cohort import draw, identities, panel


def check(d,confirm,lang,anchor):
    q=read(d/'external-v1/verified.json',QUALITY)
    require(q['advance'] and report(d,confirm,lang,anchor,q['receipts'],q['raw_reference'])==q)
    ids=identities({k:panel(f/'panels/ids.npy',k) for k,f in (
        ('wiki',confirm),('play',confirm/'second-source-score-v1'))})
    _,scores=references(confirm,lang,anchor,False)
    receipts=ledger(d/'external-v1/scores.sha256',q['receipts']);by={}
    for key,(old,_) in scores.items():
        new=[]
        for i in range(8):
            tag=f'{key}-{i}-cells/result.json'
            new.extend(read(d/'external-v1'/tag,receipts[tag])['windows']['micro'])
        require([i for i,h in ids[key]]==draw(key))
        by[key]=dict(rows=ids[key],**cohort_forecast(key,old['micro'],new,old['external']))
    return dict(external=QUALITY,sources=by,physical_measured=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('study','confirm','lang','anchor'):p.add_argument(name,type=Path)
    a=p.parse_args()
    print(json.dumps(check(a.study,a.confirm,a.lang,a.anchor),sort_keys=True,allow_nan=False))
