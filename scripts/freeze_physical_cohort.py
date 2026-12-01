"""Rebuild the registered draw and conditional forecast from the authenticated archives."""
import argparse,json
from pathlib import Path

import numpy as np

from audit_mistral_window_risk import QUALITY_PINS
from audit_qconfirm import audited_windows
from harpq.lazy_experts import bound_bytes
from harpq.physical_cohort import EIGHT,bill,draw,forecast,identities,jobs,panel


def freeze(root,lang,anchor):
    eight=json.loads(bound_bytes(root/'layer-eight-v2/result.json',EIGHT,65536))
    if not eight['online_exact'] or len(eight['periods'])!=8:raise ValueError('replication not qualified')
    folders={'wiki':root,'play':root/'second-source-score-v1'}
    ids=identities({k:panel(d/'panels/ids.npy',k) for k,d in folders.items()})
    by={}
    for k,d in folders.items():
        name='wikitext' if k=='wiki' else 'shakespeare';pin=QUALITY_PINS[name]
        q=json.loads(bound_bytes(d/'quality.json',pin,65536))
        f,w,_=audited_windows(d,lang,anchor,q['pins'],False,q['seal'] if k=='play' else None)
        if f['panel']!=q['panel']:raise ValueError('wrong comparator or panel')
        delta=np.subtract(w['micro'],w['external'])
        by[k]=dict(rows=ids[k],quality=pin,panel=q['panel'],**forecast(delta[draw(k)]))
    return dict(qualification=EIGHT,sources=by,jobs=jobs(),slice_bill=bill(16),full_bill=bill(256),
                joint_incompatible=any(v['decision']=='incompatible' for v in by.values()),physical_measured=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','lang','anchor'):p.add_argument(k,type=Path)
    a=p.parse_args();print(json.dumps(freeze(a.root,a.lang,a.anchor),sort_keys=True,allow_nan=False))
