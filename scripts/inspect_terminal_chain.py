"""Localize a rejected witness. Diagnostic counts cannot promote its clocks."""
import json
from pathlib import Path
from audit_down_loan import jsonl,H
from terminal_chain import align


def inspect(p):
    with (p/'gpu.tsv').open() as f:gpu=[(int(s),int(e),int(n),k) for s,e,n,k in (l.split() for l in f)]
    logs=jsonl(p/'terminal.jsonl');loans=jsonl(p/'loans.jsonl')[9:]
    bad=[];terminal=[];counts=[0,0]
    for i,(row,j,s,e,_,_) in enumerate(jsonl(p/'addresses.jsonl')):
        events=[v for v in gpu if s<=v[0]<e]
        rr=logs[i//9][2][j*448:(1+j)*448]
        for rec,(dma,_) in zip(rr,align(events,[r['state'] for r in rr]),strict=True):
            if dma:
                counts[1]+=1
                if rec['host_copy'][1]>dma[0]:terminal.append([row,j,rec['row'],rec['host_copy'][1]-dma[0]])
        for ent in loans[i][1]:
            counts[0]+=1
            a=ent['joined'];b=ent['uploaded'];n=ent['key'][4]
            copies=[(x-a,y-b,z) for x,y,z,k in events if k=='h2d' and x<b and a<y]
            if not copies or sum(z for _,_,z in copies)!=n or any(x<0 or y>0 for x,y,z in copies):
                bad.append([row,j,ent['key'][1],n,copies])
    return dict(counts=counts,ambiguous_common=bad,ambiguous_terminal=terminal,
                pins={n:H(p/n) for n in ('gpu.tsv','loans.jsonl','terminal.jsonl','worker.json','addresses.jsonl','temporal.jsonl')})


if __name__=='__main__':print(json.dumps(inspect(Path('profile')),sort_keys=True))
