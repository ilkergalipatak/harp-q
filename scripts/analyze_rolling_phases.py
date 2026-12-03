"""Descriptive only. Pair all three uninstrumented arms by input and decode position."""
import json
import math
from pathlib import Path
from analyze_loan_phases import table
from audit_down_loan import H,load,jsonl
from forward_phases import split
from residual_clock_strata import attribute
from wave_phases import observed_bill


def analyze(root):
    r=load(root/'report.json');w=load(root/'witness.json')
    assert H(root/'witness.json')==r['witness'];expected={}
    for m in ('early','serial'):
        p=root/('w.'+m)/'addresses.jsonl'
        assert H(p)==w['arms'][m]['pins'][p.name]
        seen=set()
        for row,j,_,_,reads,_ in jsonl(p):
            assert row in (40,41) and (row,j) not in seen;seen.add((row,j))
            x=tuple((sum(n for k,_,n in reads if k==f),sum(k==f for k,_,_ in reads)) for f in ('coupled','tail'))
            assert expected.setdefault(j,x)==x
        assert seen=={(row,j) for row in (40,41) for j in range(9)}
    ledgers={}
    for name,c in r['cells'].items():
        arm=name.split('.')[0];p=root/name/'worker.json'
        assert H(p)==c['pins'][p.name]
        for h in load(p)['rows']:
            if h['warm']:continue
            for j,s in enumerate(h['steps']):
                assert s['step']==j
                key=h['row'],j
                actual=observed_bill(s['gates'],*expected[j])
                assert (arm,key) not in ledgers
                ledgers[arm,key]=actual
    result={'parent':H(root/'report.json'),'witness':r['witness']}
    for m,n in (('early','base'),('early','serial'),('serial','base')):
        a,b=table(r,m+'.'),table(r,n+'.');ph=split(a,b);records=[]
        for row in a:
            for j in range(1,9):
                bill=ledgers[m,(row,j)];assert bill==ledgers[n,(row,j)]
                records.append((row,j,a[row][1][j-1],b[row][1][j-1],*bill))
        stages=attribute(records,set(range(40,48)))
        assert math.isclose(stages['decode_delta_per_request_ms'],ph['mean_decode_sum_delta_ms'],abs_tol=1e-7)
        result[m+'-'+n]=dict(phases=ph,traffic=stages)
    return result


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence requires assertions')
    print(json.dumps(analyze(Path.cwd()),sort_keys=True,allow_nan=False))
