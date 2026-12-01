"""Paired quality contrast only: physical dynamic vs archived calibrated fixed bands."""
import argparse,json
from pathlib import Path

import numpy as np

from audit_micro_teacher import QUALITY_PINS,read,require
from audit_physical_cohort import FREEZE
from audit_qconfirm import audited_windows
from harpq.physical_cohort import draw,jobs,selection_gain


def report(root,study,lang,anchor,pin):
    primary=read(study/'result.json',pin);design=read(study/'freeze.json',FREEZE)
    require(primary['freeze']==FREEZE)
    result={}
    for k,d in [('wiki',root),('play',root/'second-source-score-v1')]:
        q=read(d/'quality.json',QUALITY_PINS['wikitext' if k=='wiki' else 'shakespeare'])
        f,w,_=audited_windows(d,lang,anchor,q['pins'],False,q['seal'] if k=='play' else None)
        require(f['panel']==design['sources'][k]['panel'] and [i for i,_ in design['sources'][k]['rows']]==draw(k))
        s=np.asarray(w['staticmicro']);a=np.asarray(w['micro'])
        for cap in (2,4):
            positions=[i for g,key,i in jobs() if g==cap and key==k]
            cells=[primary['periods'][f'g{cap}-slice{i:03d}-{k}'] for i in positions]
            require(all(c['dense_nll']==a[i] for c,i in zip(cells,positions,strict=True)))
            result[f'g{cap}/{k}']=selection_gain((a-s)[draw(k)],[c['physical_nll'] for c in cells],s[positions])
    return dict(primary=pin,comparison='staticmicro',physical_static_measured=False,source_caps=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','study','lang','anchor'):p.add_argument(n,type=Path)
    p.add_argument('primary');a=p.parse_args()
    print(json.dumps(report(a.root,a.study,a.lang,a.anchor,a.primary),sort_keys=True,allow_nan=False))
