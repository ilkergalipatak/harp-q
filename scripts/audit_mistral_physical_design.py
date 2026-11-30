"""Reproduce the subset design screen from two locked score/ID archives."""
import argparse,json,math
from pathlib import Path
import numpy as np
from audit_mistral_window_risk import QUALITY_PINS
from audit_qconfirm import audited_windows
from harpq.lazy_experts import bound_bytes
from harpq.mistral_physical_design import design_cell


def report(root,lang,anchor):
    out={}
    for name,folder in [('wikitext',root),('shakespeare',root/'second-source-score-v1')]:
        pin=QUALITY_PINS[name];orig=json.loads(bound_bytes(folder/'quality.json',pin,65536))
        panel,w,_=audited_windows(folder,lang,anchor,orig['pins'],False,
                                  orig['seal'] if name=='shakespeare' else None)
        if panel['panel']!=orig['panel']:raise ValueError('wrong source')
        delta=np.subtract(w['micro'],w['external'])
        cells={n:design_cell(delta,n) for n in (64,128,256,512)}
        for key,which in [('paired_upper_pct_range','primary'),('stratum_upper_pct_range','coarse')]:
            if not math.isclose(cells[512][key][0],orig[which]['external']['upper_pct'],abs_tol=1e-11):
                raise ValueError('full comparator bound disagrees with original archive')
        out[name]=dict(quality_pin=pin,panel=orig['panel'],cells=cells)
    return dict(physical_measured=False,select_row_ids=False,sources=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','lang','anchor'):p.add_argument(k,type=Path)
    a=p.parse_args();print(json.dumps(report(a.root,a.lang,a.anchor),sort_keys=True,allow_nan=False))
