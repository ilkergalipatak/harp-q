"""Reject byte-accurate scratch handoffs that still do not satisfy resource admission."""
from hashlib import sha256
import json
from pathlib import Path
from rope_resource_gate import qualifies


def H(p):return sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())


def audit(w):
    control=load(w/'rope-result.json')
    assert H(w/'rope-result.json')=='637cdb634abf79f01e5f7d97644e018e4cf6f281e39f97289e1b9c6660728537'
    cl=w.parent.parent
    assert H(cl/'report.json')=='2d0d4739bca65aa1fd65741afd7c3f9f2c51624b5a84659a489f3fd40a556a92'
    old=cl/'base.0/worker.json';assert H(old)==load(cl/'report.json')['cells']['base.0']['pins']['worker.json']
    steps=load(old)['rows'][0]['steps'];hashes=[s['hashes'] for s in steps]
    bill=[[s[k] for k in ('common','gates','projection_h2d')] for s in steps]
    arms={'base':[],'renew':[]};scopes=set()
    for m,j in (('base',0),('renew',0),('renew',1),('base',1)):
        p=w/f'scratch-{m}.{j}';r=load(p/'scratch.json');s=load(p/'scope.json');b=s['after']
        assert r['hashes']==hashes and r['pack_bill']==bill and H(p/'scores.f32')==control['scores']
        assert r['mode']==m and r['closed']==(m=='renew') and (r['size'],r['need'])==(107520000,48168960)
        capacity=[r['need'],r['size']-r['need']]
        assert r['before']==capacity and r['after']==(capacity if m=='base' else [0,0])
        assert r['end']==(capacity if m=='base' else [r['need'],0])
        assert s['status']==0 and b['limits']==s['before']['limits']==[1472<<20,1536<<20,0]
        assert s['before']['scope']==b['scope'] not in scopes and not s['before']['events']['high']
        assert 0<b['peak']<=1536<<20 and all(b['events'][k]==0 for k in ('max','oom','oom_kill'))
        scopes.add(b['scope'])
        samples=[s.split(', ') for s in (p/'board.csv').read_text().splitlines()]
        assert samples and all(u=='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8' and n.isdecimal() for u,n in samples)
        board=max(int(n) for _,n in samples);assert 0<board<=2560
        excess=[g-x[0][0]-x[1][0] for g,x in zip(r['guest_observed'],bill,strict=True)]
        assert len(excess)==9 and min(excess)>=0
        arms[m].append(dict(scope=b['scope'],peak=b['peak'],high=b['events']['high'],board=board,
                            before=r['before'],after=r['after'],end=r['end'],warm_extra_guest=sum(excess)))
    return dict(arms=arms,tail=59351040,scores=control['scores'],
                pass_resource=qualifies(*[[(x['peak'],x['high']) for x in v] for v in arms.values()]))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(audit(Path.cwd()),sort_keys=True))
