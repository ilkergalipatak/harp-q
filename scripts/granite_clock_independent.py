"""Recalculate the compact clock from sealed step logs, with integer sums and Type 7 quantiles."""
import argparse
import json
from math import isclose
from pathlib import Path
import numpy as np
from audit_marian_bands import read,require
from harpq.integrity import sha256_file


def quantile95(xs):
    ordered=sorted(xs);i,r=divmod(95*(len(ordered)-1),100)
    return ordered[i]+(ordered[min(i+1,len(ordered)-1)]-ordered[i])*r/100


def price(old,new):
    for arm in (old,new):
        require(len(arm)==2 and all(len(period)==8 and all(len(prompt)==48 and
                all(type(n) is int and n>0 for n in prompt) for prompt in period) for period in arm),'bad time panel')
    def bundle(a):
        prompts=[sum(sum(a[k][i]) for k in (0,1)) for i in range(8)]
        periods=[sum(sum(row) for row in p) for p in a]
        p95=quantile95([n for p in a for row in p for n in row])
        return prompts,periods,p95
    a,ap,atail=bundle(old);b,bp,btail=bundle(new);avg=sum(b)/sum(a);tail=btail/atail
    adj=[n/o for n,o in zip(bp,ap,strict=True)];wins=sum(n<o for n,o in zip(b,a,strict=True))
    loo=[(sum(b)-b[i])/(sum(a)-a[i]) for i in range(8)]
    draws=np.random.Generator(np.random.PCG64(620458)).integers(0,8,size=(5000,8)).tolist()
    return dict(mean_ms=[sum(x)/768e6 for x in (a,b)],p95_ms=[x/1e6 for x in (atail,btail)],
                mean_ratio=avg,p95_ratio=tail,adjacent=adj,wins=wins,
                cluster_upper95=quantile95([sum(b[i] for i in ids)/sum(a[i] for i in ids) for ids in draws]),
                passes=avg<=.95 and tail<=.95 and max(adj)<1 and wins>=6,
                leave_one_out_mean_ratio=[min(loo),max(loo)])


def audit(d,pin):
    r=read(d/'clock-result.json',pin);out={}
    for budget,order in (('tight','FCCF'),('wide','CFFC')):
        arms={'F':[],'C':[]}
        for i,v in enumerate(order):
            key=f'regression/{budget}/p{i}-'+('compact' if v=='C' else 'framed')
            period=read(d/key/'period.json',r['workers'][key]['period'])
            path=d/key/'native.log';require(sha256_file(path)==period['log'],'different raw log')
            observations=[s.split() for s in path.read_text().splitlines() if s.startswith('GNCACHE ')]
            require(len(observations)==640,'incomplete clock')
            selected=[[] for _ in range(8)]
            for j,row in enumerate(observations):
                req,pos=divmod(j,64)
                require(len(row)==7 and list(map(int,row[1:3]))==[req,pos],'unsorted step')
                if req>=2 and pos>=16:selected[req-2].append(int(row[-1]))
            arms[v].append(selected)
        x=price(arms['F'],arms['C']);old=r['budgets'][budget]
        for field in ('mean_ratio','p95_ratio','cluster_upper95'):
            require(isclose(x[field],old[field],rel_tol=1e-12),'different '+field)
        for field,k in (('adjacent','adjacent_ratios'),('mean_ms','mean_ms'),('p95_ms','p95_ms')):
            require(all(isclose(a,b,rel_tol=1e-12) for a,b in zip(x[field],old[k],strict=True)),'different '+field)
        require((x['passes'],x['wins'])==(old['passes'],old['prompt_wins']),'different direction or decision')
        out[budget]=x
    require(r['exact'] and r['latency'] and r['passes']==all(x['passes'] for x in out.values()),'invalid decision')
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('result_sha')
    a=p.parse_args();print(json.dumps(audit(a.study,a.result_sha),sort_keys=True,allow_nan=False))
