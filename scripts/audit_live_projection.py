"""Replay layer I/O, full scores and original nine KV identities across independent processes."""
from hashlib import sha256
import json
from pathlib import Path
from live_projection import check_step


def audit(root):
    def H(p):return sha256(p.read_bytes()).hexdigest()
    def load(p):return json.loads(p.read_bytes())
    assert (root/'terminal.status').read_text()=='0\n'
    parent=root.parent
    assert H(parent/'report.json')=='7c30952166f1b99cefe7eb6d9878cace52070b36a72db496ec54d75abd5d4355'
    old=load(parent/'report.json')
    assert H(parent/'all.0/elastic.json')==old['arms']['all'][0]['receipt']
    known=load(parent/'all.0/elastic.json');scopes=set();arms={}
    for name in ('reference','native.0','native.1'):
        p=root/name; r=load(p/'elastic.json'); s=load(p/'scope.json')
        a,b=s['before'],s['after'];scope=r['scope']
        assert s['status']==0 and a['scope']==scope==b['scope'] not in scopes
        scopes.add(scope)
        assert a['limits']==b['limits']==[1472<<20,1536<<20,0] and 0<b['peak']<=1536<<20
        assert not any(b['events'][k] for k in ('max','oom','oom_kill')) and not a['events']['high']
        assert r['mode']=='all' and r['row']==4 and r['bytes']==400490496 and r['steps']==known['steps']
        assert r['plan']==known['plan'] and all(g>=v['common'][0]+v['gates'][0] for g,v in zip(r['guest'],r['steps'],strict=True))
        assert H(p/'scores.f32')==old['full_score'] and (p/'scores.f32').stat().st_size==9*128000
        steps=[json.loads(l) for l in (p/'projection.jsonl').read_text().splitlines()];assert len(steps)==9
        for j,v in enumerate(steps):
            check_step(v,j)
            if name=='reference':
                for k,f in (('input','x'),('output','y')):
                    assert H(p/f'{j}.{f}.f32')==v[k]
            else:assert not list(p.glob('*.x.f32')) and not list(p.glob('*.y.f32'))
        assert H(p/'projection.jsonl')==H(root/'reference/projection.jsonl')
        board=[l.split(', ') for l in (p/'board.csv').read_text().splitlines()]
        assert board and all(u=='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8' and z.isdecimal() for u,z in board)
        peak=max(int(z) for _,z in board);assert 0<peak<=2560
        arms[name]=dict(scope=scope,peak=b['peak'],high=b['events']['high'],board=peak,
                        pins={k:H(p/k) for k in ('projection.jsonl','scope.json','elastic.json','board.csv','scores.f32')})
    return dict(numeric_pass=True,resource_pass=all(v['high']==0 for v in arms.values()),arms=arms,
                source=H(root/'source.sha256'),bridge=H(root/'live.so'),prior=H(parent/'report.json'))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(audit(Path.cwd()),sort_keys=True))
