"""Audit the separate breadth screen from the original prompts and immutable manifest (no GPU)."""
import argparse
from pathlib import Path
import numpy as np

from audit_memory_envelope import bound,packet_plan,read
from budget_scope import save
from harpq.history_lookup import PANEL_ROWS,panel_layout,panel_summary
from harpq.integrity import sha256_file
from harpq.repaired_envelope import UPPER_IDS,PACKAGE
from sustained_auth import LIBS


def audit(a):
    d=read(a.panel);rec=d['records'];summary=panel_summary(rec)
    ids=np.load(bound(a.ids,UPPER_IDS),allow_pickle=False)
    model=read(bound(a.package/'receipt.json',PACKAGE))
    catalog=read(bound(a.package/'weights/manifest.json',model['manifest_sha256']))
    steps=[packet_plan(catalog,256,256,warm,True,stages=2)[0] for warm in (False,True)]
    if (d['width']!=8 or d['device']!='NVIDIA GeForce RTX 4090' or (d['package'],d['ids'],d['library'])!=
            (PACKAGE,UPPER_IDS,LIBS['helper']) or summary!=d['summary'] or
            any(rec[str(r)]['prompt']!=ids[r,:16].tolist() for r in PANEL_ROWS)):
        raise ValueError('changed cohort inputs or summary')
    for i,(s,(phase,rows,pos)) in enumerate(zip(d['steps'],panel_layout(rec),strict=True)):
        if s!=dict(phase=phase,rows=rows,position=pos,traffic=steps[int(i>0)]):
            raise ValueError('incorrect active requests, phase or packet traffic')
    return dict(panel=sha256_file(a.panel),charge_verified_forwards=len(d['steps']),summary=summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('panel','ids','package','out'):p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args();save(args.out,audit(args))
