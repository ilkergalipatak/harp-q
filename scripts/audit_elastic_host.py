"""Replay actual cgroup observations and exact disk/H2D bills, not warm-up latency."""
from hashlib import sha256
import json
from pathlib import Path
from elastic_bill import bill
from elastic_host import replay


def H(p):return sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())


def audit(w):
    cl=w.parent
    assert H(cl/'report.json')=='2d0d4739bca65aa1fd65741afd7c3f9f2c51624b5a84659a489f3fd40a556a92'
    pins=load(cl/'report.json')['cells']['base.0']['pins'];base=cl/'base.0'
    assert H(base/'worker.json')==pins['worker.json'] and H(base/'scores.f32')==pins['scores.f32']
    warm=load(base/'worker.json')['rows'][0];assert warm['row']==4 and warm['warm']
    with (base/'scores.f32').open('rb') as f:score=sha256(f.read(9*128000)).hexdigest()
    arms={k:[] for k in ('all','none','adaptive')};scopes=set();plan=None
    for c in ('all.0','adaptive.0','none.0','none.1','adaptive.1','all.1'):
        m=c.split('.')[0];p=w/c;r=load(p/'elastic.json');s=load(p/'scope.json');a,b=s['before'],s['after']
        assert s['status']==0 and a['scope']==r['scope']==b['scope'] not in scopes and not a['events']['high']
        scopes.add(r['scope']);assert a['limits']==b['limits']==[1472<<20,1536<<20,0] and 0<b['peak']<=b['limits'][1]
        assert all(b['events'][k]==0 for k in ('max','oom','oom_kill'))
        samples=[s.split(', ') for s in (p/'board.csv').read_text().splitlines()]
        assert samples and all(u=='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8' and n.isdecimal() for u,n in samples)
        board=max(int(n) for _,n in samples);assert 0<board<=2560
        assert H(p/'scores.f32')==score and (p/'scores.f32').stat().st_size==9*128000
        if plan is None:plan=r['plan']
        assert r['plan']==plan and len(plan)==29 and sum(plan.values())==400490496
        assert (r['mode'],r['row'],r['limit'],r['reserve'])==(m,4,1472<<20,55640064)
        kept=replay(plan,r['trace'],r['limit'],r['reserve'],m);n=sum(kept.values());assert n==r['bytes']
        disk=calls=dma=extras=0
        for j,(v,ref,guest) in enumerate(zip(r['steps'],warm['steps'],r['guest'],strict=True)):
            expected=set(plan) if not j else set(plan)-set(kept)
            reads=v['reads']
            assert len(reads)==len(expected) and {name for name,_ in reads}==expected and all(z==plan[name] for name,z in reads)
            assert j==v['j']==ref['step'] and v['hashes']==ref['hashes'] and v['gates']==ref['gates'] and v['h2d']==ref['projection_h2d']
            assert v['common']==([2071461888,160] if not j else [997982208-n,73-len(kept)])
            assert v['ram_hits']==([0,0] if not j else [n,len(kept)])
            cost=v['common'][0]+v['gates'][0];assert guest>=cost
            disk+=cost;calls+=v['common'][1]+v['gates'][1];dma+=v['h2d'][0]+v['gates'][0];extras+=guest-cost
        assert (disk,calls,dma)==bill(n,len(kept))
        arms[m].append(dict(kept=len(kept),ram=n,model_reads=disk,calls=calls,h2d=dma,
                            extra_guest=extras,peak=b['peak'],high=b['events']['high'],board=board,
                            scope=b['scope'],receipt=H(p/'elastic.json')))
    assert all(v['ram']==400490496 for v in arms['all']) and all(v['ram']==0 for v in arms['none'])
    return dict(arms=arms,full_score=score,resource_pass=all(v['high']==0 and v['kept']>0 for v in arms['adaptive'])
                and any(v['kept']<29 for v in arms['adaptive']))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(audit(Path.cwd()),sort_keys=True))
