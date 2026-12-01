"""Price an unattainable whole-window switch on the already frozen external cohort."""
import argparse
import json
from pathlib import Path

import numpy as np
from audit_micro_teacher import QUALITY_PINS,read,require
from audit_physical_cohort import FREEZE
from audit_qconfirm import audited_windows
from harpq.physical_cohort import draw,window_policy_floor


def screen(root,lang,anchor):
    design=read(root/'quality-slice-v1/freeze.json',FREEZE);out={}
    for key,name,d in [('wiki','wikitext',root),('play','shakespeare',root/'second-source-score-v1')]:
        quality=read(d/'quality.json',QUALITY_PINS[name]);prior=design['sources'][key]
        panel,losses,_=audited_windows(d,lang,anchor,quality['pins'],False,quality.get('seal') if key=='play' else None)
        indices=draw(key)
        require(prior['panel']==panel['panel']==quality['panel'] and prior['quality']==QUALITY_PINS[name]
                and indices==[i for i,_ in prior['rows']])
        r=window_policy_floor(*(np.asarray(losses[arm])[indices] for arm in ('micro','staticmicro','external')))
        require(abs(r['dynamic']['dense_upper_nll']-prior['dense_upper_nll'])<1e-12)
        out[key]=r
    return dict(freeze=FREEZE,sources=out,joint_ruled_out=any(r['decision']=='ruled_out' for r in out.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','lang','anchor'):p.add_argument(key,type=Path)
    print(json.dumps(screen(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
