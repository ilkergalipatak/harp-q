"""Resource-only paired audit. Refuse unmatched starts, pressure events or changed outputs."""
import json
from pathlib import Path
import sys

from audit_elastic_host import H, load
from elastic_bill import bill
from elastic_host import replay
from headroom_screen import BAND, TARGET, pad_bytes


def cell(p):
    parent = p.parent.parent
    assert H(parent/'report.json') == '7c30952166f1b99cefe7eb6d9878cace52070b36a72db496ec54d75abd5d4355'
    old = load(parent/'report.json')
    assert H(parent/'all.0/elastic.json') == old['arms']['all'][0]['receipt']
    ref = load(parent/'all.0/elastic.json')
    assert H(p/'scores.f32') == old['full_score']
    m = p.name.split('.')[0]
    f,r,s = [load(p/x) for x in ('fixture.json','elastic.json','scope.json')]
    assert m in ('adaptive','none') and f['admitted'] is True and f['mode']==r['mode']==m
    assert (f['target'],f['band'],f['pad'])==(TARGET,BAND,pad_bytes(f['before']))
    assert abs(f['after']-TARGET)<=BAND and f['after']==r['trace'][0][2]
    assert (r['row'],r['reserve'],r['limit'])==(4,55640064,1472<<20) and ref['plan']==r['plan']
    a,b=s['before'],s['after']
    assert s['status']==0 and a['limits']==b['limits']==[1472<<20,1536<<20,0]
    assert 0<b['peak']<=b['limits'][1] and a['scope']==b['scope']==r['scope']
    assert all(a['events'][k]==b['events'][k]==0 for k in ('high','max','oom','oom_kill'))
    samples=[x.split(', ') for x in (p/'board.csv').read_text().splitlines()]
    assert samples and all(u=='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8' and n.isdecimal() for u,n in samples)
    board=max(int(n) for _,n in samples); assert 0<board<=2560
    plan=r['plan']; kept=replay(plan,r['trace'],r['limit'],r['reserve'],m); n=sum(kept.values())
    assert n==r['bytes'] and len(plan)==29 and len(r['steps'])==9
    disk=calls=dma=0
    for j,(v,original,g) in enumerate(zip(r['steps'],ref['steps'],r['guest'],strict=True)):
        assert all(v[k]==original[k] for k in ('j','gates','h2d','hashes')) and v['j']==j
        due=plan.keys()-kept.keys() if j else plan.keys()
        assert len(v['reads'])==len(due) and dict(v['reads'])=={k:plan[k] for k in due}
        assert v['ram_hits']==([n,len(kept)] if j else [0,0])
        assert v['common']==([997982208-n,73-len(kept)] if j else [2071461888,160])
        charge=v['common'][0]+v['gates'][0]; assert g>=charge
        disk+=charge; calls+=v['common'][1]+v['gates'][1]; dma+=v['h2d'][0]+v['gates'][0]
    assert (disk,calls,dma)==bill(n,len(kept))
    return dict(kept=len(kept),ram=n,disk=disk,calls=calls,h2d=dma,board=board,
                peak=b['peak'],high=b['events']['high'],scope=b['scope'],start=f['after'],pad=f['pad'],
                pins={k:H(p/k) for k in ('fixture.json','elastic.json','board.csv','scope.json','scores.f32')})


def report(root):
    arms={f'{m}.{i}':cell(root/f'{m}.{i}') for i in (0,1) for m in ('adaptive','none')}
    assert len({v['scope'] for v in arms.values()})==4
    passed=True
    for i in (0,1):
        a,z=arms[f'adaptive.{i}'],arms[f'none.{i}']
        assert z['kept']==0 and abs(a['start']-z['start'])<=BAND
        passed=passed and 0<a['kept']<29 and a['disk']<z['disk']
    return dict(arms=arms,resource_pass=passed)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    action,path=sys.argv[1:]
    print(json.dumps({'cell':cell,'report':report}[action](Path(path)),sort_keys=True))
