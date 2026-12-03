"""Offline cross-check of GPU-0 mincore witnesses against the original warm reference."""
import json
from pathlib import Path

from audit_elastic_host import H, audit, load
from elastic_bill import bill
from elastic_host import replay
from reserve_replay import summarize


def verify(root):
    assert H(root/'report.json') == '7c30952166f1b99cefe7eb6d9878cace52070b36a72db496ec54d75abd5d4355'
    parent = audit(root)
    assert parent == load(root/'report.json')
    reference = load(root/'all.0/elastic.json')
    scopes = {arm['scope'] for group in parent['arms'].values() for arm in group}
    results = []
    for i in range(2):
        leaf = root / f'witness.{i}'
        r = load(leaf/'elastic.json')
        physical = load(leaf/'resident.json')
        scope = load(leaf/'scope.json')
        before, after = scope['before'], scope['after']
        assert scope['status'] == 0 and before['scope'] == r['scope'] == after['scope'] not in scopes
        scopes.add(r['scope'])
        assert before['limits'] == after['limits'] == [1472<<20, 1536<<20, 0]
        assert 0 < after['peak'] <= after['limits'][1]
        assert all(before['events'][k] == after['events'][k] == 0 for k in ('high','max','oom','oom_kill'))
        samples = [line.split(', ') for line in (leaf/'board.csv').read_text().splitlines()]
        assert samples and all(u=='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8' and n.isdecimal() for u,n in samples)
        board = max(int(n) for _,n in samples)
        assert 0 < board <= 2560 and H(leaf/'scores.f32') == parent['full_score']
        assert (r['mode'],r['row'],r['limit'],r['reserve']) == ('adaptive',4,1472<<20,55640064)
        plan = r['plan']
        assert plan == reference['plan'] and len(plan) == len(physical) == 29
        kept = replay(plan,r['trace'],r['limit'],r['reserve'],r['mode'])
        summary = summarize(physical,r['trace'],r['limit'])
        n = sum(kept.values())
        assert n == r['bytes'] and summary['kept'] == len(kept)
        disk = calls = dma = 0
        for j,(v,ref,g) in enumerate(zip(r['steps'],reference['steps'],r['guest'],strict=True)):
            assert all(v[k] == ref[k] for k in ('j','hashes','gates','h2d')) and v['j']==j
            due = plan.keys() if j==0 else plan.keys()-kept.keys()
            assert len(v['reads'])==len(due) and dict(v['reads'])=={k:plan[k] for k in due}
            assert v['ram_hits']==([0,0] if not j else [n,len(kept)])
            assert v['common']==([2071461888,160] if not j else [997982208-n,73-len(kept)])
            cost = v['common'][0]+v['gates'][0]
            assert g >= cost
            disk += cost
            calls += v['common'][1]+v['gates'][1]
            dma += v['h2d'][0]+v['gates'][0]
        assert (disk,calls,dma)==bill(n,len(kept))
        results.append(dict(**summary,model_reads=disk,h2d=dma,peak=after['peak'],board=board,
                            high=after['events']['high'],scope=after['scope'],pins={
                                k:H(leaf/k) for k in ('elastic.json','resident.json','board.csv','scope.json','scores.f32')}))
    return dict(witnesses=results,parent=H(root/'report.json'),full_score=parent['full_score'])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(verify(Path.cwd()),sort_keys=True))
