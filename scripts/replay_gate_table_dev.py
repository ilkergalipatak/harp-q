"""Second-machine arithmetic check of the compact W6 development report."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np


def replay(report):
    w=report['windows']
    if set(w)!={'original','anchor','table','q4'}:raise ValueError('missing arm means')
    for windows in w.values():
        if set(windows)!={'prefill','suffix'} or any(len(x)!=64 or not all(
            math.isfinite(z) and z>=0 for z in x) for x in windows.values()):
            raise ValueError('invalid window averages')
    ix=np.random.Generator(np.random.PCG64(620476)).integers(0,64,(10000,64))
    advance=True;result={}
    for arm in ('original','anchor','q4'):
        pre,suf=([a-b for a,b in zip(w['table'][k],w[arm][k])] for k in ('prefill','suffix'))
        draws=sorted(math.fsum(suf[i] for i in row)/64 for row in ix)
        p=.95*(len(draws)-1);j=int(p)
        upper=draws[j]+(p-j)*(draws[j+1]-draws[j])
        prompt=math.fsum(pre)/64;suffix=math.fsum(suf)/64;total=(prompt+3*suffix)/4
        pair=report['vs_q4'] if arm=='q4' else report['primary']['pairs'][arm]
        for k,n in [('prompt_nll',prompt),('all_nll',total),('suffix_nll',suffix),('suffix_upper95',upper)]:
            if not math.isclose(pair[k],n,abs_tol=1e-12,rel_tol=0):raise ValueError('arithmetic mismatch')
        if arm!='q4':
            passed=upper<0 and total<=0
            if pair['pass']!=passed:raise ValueError('wrong decision')
            advance &= passed
        result[arm]=[100*math.expm1(v) for v in (suffix,upper)]
    if advance!=report['primary']['advance']:raise ValueError('joint decision mismatch')
    return dict(advance=advance,relative_ppl_pct=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('report',type=Path);p.add_argument('pin')
    a=p.parse_args();data=a.report.read_bytes()
    if sha256(data).hexdigest()!=a.pin:raise ValueError('compact report digest mismatch')
    print(json.dumps(replay(json.loads(data)),sort_keys=True))
