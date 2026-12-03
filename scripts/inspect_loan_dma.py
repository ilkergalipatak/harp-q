"""Explain, but never admit, an ambiguous timestamp-only loan witness."""
import json
from pathlib import Path
from collections import Counter
from harpq.integrity import sha256_file as H


def inspect(p):
    with (p/'gpu.tsv').open() as f:acts=[(int(a),int(b),int(n)) for a,b,n,k in (l.split() for l in f) if k=='h2d']
    failures=[];types=Counter();total=0
    with (p/'loans.jsonl').open() as f:
        for epoch,loans in map(json.loads,f):
            if epoch<9:continue
            for v in loans:
                total+=1;n=v['key'][4];a=v['joined'];b=v['uploaded']
                copies=[(s-a,e-b,z) for s,e,z in acts if s<b and a<e]
                if not copies or not all(x>=0 and y<=0 for x,y,z in copies) or sum(z for x,y,z in copies)!=n:
                    failures.append([epoch,v['key'][1],n,copies])
                    types[str([(x<0,y>0,z) for x,y,z in copies])]+=1
    return dict(total=total,failed=len(failures),kinds=types,examples=failures[:4],
                pins={n:H(p/n) for n in ('gpu.tsv','loans.jsonl','worker.json','addresses.jsonl','temporal.jsonl','admission.json')})


if __name__=='__main__':print(json.dumps({n:inspect(Path('w.'+n)) for n in ('serial','early')},sort_keys=True))
