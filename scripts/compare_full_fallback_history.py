"""Compare a real full-upper history with qualified selective histories at matched caps."""
import argparse,json
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_fallback_history import MANIFEST,admission_limits,choose_slots,depth,one,qlang,read,bound_bytes

def compare(a):
    matched=read(a.matched,a.primary)
    if not matched['qualified']:raise ValueError('primary failed; no full comparison')
    idx=read(a.manifest,MANIFEST)['matrices'];g,h,_=admission_limits(2)
    slots=choose_slots(idx,{n:depth(n,full=True) for n in idx},g-(8<<20),h-(8<<20))
    ids=np.load(BytesIO(bound_bytes(a.panel,qlang.PINS['fit'],65536)),allow_pickle=False)[0]
    full=read(a.root/'full/result.json',a.full,8<<20)
    baseline,_=one('full',full,a.root/'full',ids,idx,slots,None)
    rows={}
    for arm,sel in matched['arms'].items():
        r=read(a.root/arm/'result.json',matched['raw'][arm],8<<20)
        if full['boot']!=r['boot'] or full['scope']==r['scope'] or sel['shared_startup_file_device']!=baseline['shared_startup_file_device']:
            raise ValueError('unmatched comparison')
        def ratio(k):return (100*(np.asarray(sel[k])/baseline[k]-1)).tolist()
        rows[arm]=dict(warm_file_h2d_pct=ratio('warm_file_h2d'),prefill_file_h2d_pct=ratio('prefill_file_h2d'),
            descriptive_mean_p95_ms_pct=ratio('warm_mean_p95_ms'),
            single_history_suffix_ppl_pct=float(100*np.expm1(sel['suffix_nll']-baseline['suffix_nll'])))
    return dict(full=baseline,vs_full=rows,full_receipt=a.full,compact_report=a.primary)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','matched','manifest','panel'):p.add_argument(k,type=Path)
    for k in ('primary','full'):p.add_argument(k)
    print(json.dumps(compare(p.parse_args()),sort_keys=True,allow_nan=False))
