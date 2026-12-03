"""Separate fresh clocks by the actually observed HARP tail bill; native has no such policy."""
import json
import math
from pathlib import Path
from audit_down_loan import H,load,jsonl
from analyze_loan_phases import table
from forward_phases import split
from residual_clock_strata import attribute
from wave_phases import observed_bill


def analyze(root):
    p=root/'external';r=load(p/'report.json');current=load(root/'report.json')
    assert r['parent']==H(root/'report.json') and H(root/'witness.json')==current['witness']
    path=root/'w.early/addresses.jsonl'
    assert H(path)==load(root/'witness.json')['arms']['early']['pins'][path.name]
    pattern={}
    for row,j,_,_,reads,_ in jsonl(path):
        pair=tuple((sum(z for k,_,z in reads if k==target),sum(k==target for k,_,_ in reads))
                   for target in ('coupled','tail'))
        assert row in (40,41) and pattern.setdefault(j,pair)==pair
    fresh,native,old=table(r,'a'),table(r,'q'),table(current,'early.')
    diff=split(fresh,native);repeat=split(fresh,old)
    records=[]
    for name,c in r['cells'].items():
        if not name.startswith('a'):continue
        fp=p/name/'worker.json';assert H(fp)==c['pins'][fp.name]
        for h in load(fp)['rows']:
            if h['warm']:continue
            row=h['row']
            for j,x in enumerate(h['steps'][1:],1):
                assert x['step']==j and x['ns']/1e6==fresh[row][1][j-1]
                count,paid=observed_bill(x['gates'],*pattern[j])
                records.append((row,j,fresh[row][1][j-1],native[row][1][j-1],count,paid))
    traffic=attribute(records,set(range(40,48)))
    assert math.isclose(diff['mean_decode_sum_delta_ms'],traffic['decode_delta_per_request_ms'],abs_tol=1e-7)
    return dict(parent=r['parent'],external=H(p/'report.json'),vs_native=diff,repeat_harp=repeat,
                by_harp_read=traffic)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence requires assertions')
    print(json.dumps(analyze(Path.cwd()),sort_keys=True,allow_nan=False))
