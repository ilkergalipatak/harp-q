"""Recalculate timing ratios from integer step receipts, independently of the primary reducer."""
import argparse
import json
from math import isclose
from pathlib import Path

from audit_fallback_history import read
from harpq.rank_paired_clock import paired


def check(root, result_sha):
    summary=read(root/'free-verified.json',result_sha)
    result={}
    for row in (0,32):
        for gib in (2,4):
            key=f'r{row}-{gib}';clocks=[]
            for arm in 'QE':
                case=key+arm
                r=read(root/case/'free-learned/result.json',summary['cells'][case]['result_sha'],16<<20)
                if [s['start'] for s in r['steps']]!=[0,*range(16,64)]:raise ValueError('missing position')
                clocks.append([s['ns'] for s in r['steps'] if s['start']>=18])
            values=paired(*clocks);reported=summary['early_vs_queue_pct'][key]
            if any(not isclose(values[m+'_pct'],reported[m+'_ms'],rel_tol=1e-12,abs_tol=1e-12) for m in ('mean','p95')):
                raise ValueError('inconsistent reduction')
            result[key]=values
    passed=all(v[m]<=-5 for v in result.values() for m in ('mean_pct','p95_pct'))
    if passed!=summary['passed_clock']:raise ValueError('gate disagreement')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('result_sha')
    a=p.parse_args();print(json.dumps(check(a.root,a.result_sha),sort_keys=True,allow_nan=False))
