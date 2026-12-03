"""Time the qualified startup-scratch graph, authenticated by history ID in both orders."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import qualify_renewed_endpoint as renewed
from confirmation_endpoint import pair
from renewed_clock import decision

q=renewed.prior
QR=Path(os.environ['QR']);P0=Path(os.environ['P0']);P1=Path(os.environ['P1'])
ALL='e26a2edeb30e33c7f05535d98dbd3e5a586a8fab1540837d7b19575bab5161cb'
PINS=(
    'e60b1f21e848787e2d16a44cdcc610a60ce0177931071168ad30356252e488c7',
    '2744bae95accda46c57382ab155714e7fcd93bfd8a2ff56b3f0d4e80eac67c53',
    '631f1c1703a4f3d17ce077af0818db71f2cf4a01e5ee0757c864eb327846cc2e',
    'ef1b347d6666c0c1172470731e836da25ec9a01530fce7314ed3d615b77bec9a',
    'c939106b6b3643acc607a21e1547c7b447caee2ea01492d8f47fdd41987e102e',
    'ca3e05d20ab422b1ac7b7e692d015c8a055f71eb62130fb95e4c023ae7de2929',
    '256f1023d566c2ba7c19c33be50e90756528a79962ca176b60866f5d93d7e0f5',
    'c48c12d920d7d3e46e94089e85cdf31c1756fdd978e31abfa19d38d6d5c02937')


def registered():
    assert (QR/'connected.status').read_text()=='0\n' and q.H(QR/'all-pairs.json')==ALL
    assert len({QR,P0,P1})==3 and all(p.parent==q.CL for p in (QR,P0,P1))
    assert all(q.H(QR/f'pair.{b}.json')==pin for b,pin in enumerate(PINS))
    return q.registration()['jobs']


@contextmanager
def at(period):
    assert period in (0,1)
    def choose(inputs,original,b):
        assert original==0
        return pair(inputs,period,b)
    with patch.object(q,'ROOT',(P0,P1)[period]),patch.object(q,'pair',choose):
        yield


def verify(period,b,mode):
    assert mode in q.MODES and b in range(8) and q.H(QR/f'pair.{b}.json')==PINS[b]
    with at(period):
        cell=renewed.check(b,mode)
        source=q.load(QR/f'pair.{b}.json')['arms']['base']
        states=dict(zip(source['rows'],[source['states'][i:i+9] for i in (0,9,18)],strict=True))
        assert cell['states']==[h for row in cell['rows'] for h in states[row]]
        work=q.load(q.ROOT/f'{b}.{mode}'/'worker.json')['rows']
        ticks={r['row']:[s['ns'] for s in r['steps']] for r in work if not r['warm']}
        assert list(ticks)==list(cell['rows'][1:]) and all(len(v)==9 and all(type(n)==int and n>0 for n in v) for v in ticks.values())
    return dict(scope=cell['scope'],host=cell['host_bytes'],board=cell['board_mib'],ticks=ticks,
                pins=cell['files'],handoff=cell['handoff'])


def report():
    jobs=registered()
    assert (P0/'plan.tsv').read_text().splitlines()==['\t'.join(map(str,job)) for job in jobs]
    assert (P0/'checked.tsv').read_text()==(P0/'plan.tsv').read_text()
    scopes={a['scope'] for b in range(8) for a in q.load(QR/f'pair.{b}.json')['arms'].values()}
    assert len(scopes)==24
    periods=[{},{}];peaks=[];boards=[];receipts=[]
    for period,b,m in jobs:
        v=verify(period,b,m);root=(P0,P1)[period];f=root/f'{b}.{m}'/'cell.json'
        assert json.loads(json.dumps(v))==q.load(f) and v['scope'] not in scopes
        scopes.add(v['scope']);peaks.append(v['host']);boards.append(v['board']);receipts.append(q.H(f))
        for row,ns in v['ticks'].items():
            arms=periods[period].setdefault(row,{})
            assert m not in arms;arms[m]=ns
    assert len(scopes)==72
    return dict(parent=ALL,plan=q.H(q.CL/'inputs.json'),clock_cells=48,peak_host=max(peaks),
                peak_board=max(boards),receipts=receipts,**decision(periods))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    op,*rest=sys.argv[1:]
    if op=='plan' and not rest:
        for job in registered():print(*job,sep='\t')
    elif op=='report' and not rest:print(json.dumps(report(),sort_keys=True,allow_nan=False))
    elif op in ('run','verify') and len(rest)==3:
        p,b=map(int,rest[:2]);m=rest[2]
        if op=='run':
            with at(p):renewed.run(b,m)
        else:print(json.dumps(verify(p,b,m),sort_keys=True,allow_nan=False))
    else:raise ValueError('unknown panel action')
