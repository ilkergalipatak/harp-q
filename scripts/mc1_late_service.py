"""Client-visible means and the first request's additive latency bill, from original events."""
import argparse
import json
from pathlib import Path
from statistics import mean
from audit_micro_teacher import ledger,read,require
from harpq.mc1_service_cost import service_metrics


def service(study,pin):
    report=read(study/'verified.json',pin)
    require(report['clock'] and len(report['periods'])==8 and report['release_after']==2)
    pins=ledger(study/'receipts.sha256',report['ledger'])
    groups={}
    for tag,period in report['periods'].items():
        key=tag+'/stream.json';raw=read(study/key,pins[key])
        ready,=[t for line,t in raw['events'] if line.startswith('READY ')]
        times=[[t for line,t in raw['events'] if line.startswith(f'TOKEN {lane} ')] for lane in (0,1)]
        v=service_metrics(ready,raw['writes'][1][1],times);clock=period['timing']
        require(v['ms_to_both']==clock['makespan_ns']/1e6 and v['ttft_ns']==clock['ttft_ns'] and
                v['completion_ns']==clock['completion_ns'] and v['gaps_ns']==clock['itl_ns'])
        cap,_,policy=tag.split('-')
        group=groups.setdefault(cap,{}).setdefault(policy,{})
        order=period['order'][0];require(order not in group);group[order]=dict(v,makespan_ns=clock['makespan_ns'])
    result={}
    for cap,by_arm in groups.items():
        arms={}
        for policy,by_order in by_arm.items():
            require(set(by_order)=={'wiki','play'});v=list(by_order.values())
            def ms(key):return [mean(c)/1e6 for c in zip(*(x[key] for x in v),strict=True)]
            arms[policy]=dict(mean_ms_to_both=mean(x['ms_to_both'] for x in v),ttft_ms=ms('ttft_ns'),
                              completion_ms=ms('completion_ns'),first_components_ms=ms('first_components_ns'))
        s,p=[by_arm[k] for k in ('serial','paired')]
        pairs=[(s[k],p[k]) for k in ('wiki','play')]
        a,b=(sum(row[i]['makespan_ns'] for row in pairs) for i in (0,1))
        c,d=(sum(row[i]['completion_ns'][0] for row in pairs) for i in (0,1))
        wins=sum(x['makespan_ns']>y['makespan_ns'] for x,y in pairs)
        gate=report['caps'][cap[1:]]['clock']
        require(gate['makespan_ratio']==b/a and gate['first_completion_ratio']==d/c and
                gate['order_wins']==wins and gate['passes']==(wins==2 and 10*b<=9*a and 10*d<=11*c))
        result[cap]=dict(arms=arms,first_delta_components_ms=[y-x for x,y in zip(
            arms['serial']['first_components_ms'],arms['paired']['first_components_ms'],strict=True)],
            order_ratios=[y['makespan_ns']/x['makespan_ns'] for x,y in pairs],gate=gate)
    return dict(clock_pin=pin,physical_exact=report['physical_exact'],passes=report['advance'],caps=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('sha')
    a=p.parse_args();print(json.dumps(service(a.study,a.sha),sort_keys=True,allow_nan=False))
