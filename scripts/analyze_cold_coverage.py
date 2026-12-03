"""Price checked service vs actual coupled/terminal proofs and actual GPU activity."""
import json
from pathlib import Path
from audit_down_loan import H,load,jsonl
from cold_span_coverage import breakdown


def analyze(root):
    w=load(root/'witness.json');assert w['qualifies'];out={}
    for arm,summary in w['arms'].items():
        d=root/('w.'+arm)
        for n in ('cold.jsonl','temporal.jsonl','gpu.tsv','addresses.jsonl'):
            assert H(d/n)==summary['pins'][n]
        with (d/'gpu.tsv').open() as f:device=[tuple(map(int,line.split()[:2])) for line in f]
        aa=jsonl(d/'addresses.jsonl');ts=jsonl(d/'temporal.jsonl')
        for row,epoch,recs,_ in jsonl(d/'cold.jsonl')[1:]:
            r,j,s,e,_,_=aa[epoch-9];assert (r,j)==(row,0)
            jobs=[(q['start'],q['verified']) for q in recs]
            checks=[(a,b) for tag,r,k,a,b in ts[epoch] if tag=='verify']
            assert len(jobs)==32 and len(checks)==1120 and all(s<=a<b<=e for a,b in jobs+checks)
            v=breakdown(jobs,checks,[(a,b) for a,b in device if s<=a<e])
            assert abs(v['service']/1e6-summary['rows'][row-40]['service_ms'])<1e-6
            out[f'{arm}.{row}']={k:t/1e6 for k,t in v.items()}
    return dict(witness=H(root/'witness.json'),ms=out)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(analyze(Path.cwd()),sort_keys=True,allow_nan=False))
