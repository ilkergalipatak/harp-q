"""Summarize an archived anonymous-copy diagnostic without running another clock."""
import json
from pathlib import Path
from statistics import median
from harpq.integrity import sha256_file as H
from probe_wave_copy_cost import ORDER,materializations


def audit(p):
    v=json.loads(p.read_bytes());rows=v['rows'];cores=set();data={}
    assert len(rows)==len(ORDER)
    for (f,t),(i,j,c) in zip(ORDER,rows,strict=True):
        assert (f,t)==(i,j) and c['allocator']==(['131072']*2 if f else [None]*2)
        seq=materializations(bool(t));assert (c['calls'],c['bytes'])==(len(seq),sum(seq))
        cores.add(c['cpu']);warm,*runs=c['records'];assert len(runs)==4 and warm['ns']>0
        assert all(r['ns']>0 and r['minflt']>=0 and r['read']==r['majflt']==0 for r in runs)
        data.setdefault(f'{f}.{t}',[]).append(dict(ms=median(r['ns']/1e6 for r in runs),
                                                     minflt=median(r['minflt'] for r in runs)))
    assert len(cores)==1 and data==v['summary']
    results={}
    for t,name in ((0,'parent_only'),(1,'parents_and_terminal')):
        def pooled(f,metric):return median(x[metric] for x in data[f'{f}.{t}'])
        normal,fixed=pooled(0,'ms'),pooled(1,'ms')
        results[name]=dict(default_ms=normal,fixed_ms=fixed,ratio=fixed/normal,
                           default_minflt=pooled(0,'minflt'),fixed_minflt=pooled(1,'minflt'))
    return dict(source=H(p),results=results)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence requires assertions')
    print(json.dumps(audit(Path('copy-cost.json')),sort_keys=True,allow_nan=False))
