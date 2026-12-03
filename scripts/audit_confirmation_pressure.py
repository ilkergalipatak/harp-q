"""Offline only: identify the rejected qualification, not a numerical or clock win."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from confirmation_pressure import locate


def audit(first, diag):
    def lines(p): return [json.loads(x) for x in p.read_text().splitlines()]
    expected = ('qualify.4ZqV4N','endpoint-diag.fAHsZJ')
    assert first.parent == diag.parent and (first.name,diag.name) == expected
    assert not any((first/f'0.{m}').exists() for m in ('early','serial'))
    v = locate(lines(diag/'warm-only/warm-phases.jsonl'),lines(diag/'0.base/diagnostic.jsonl'))
    receipts = {}
    for p, status in [(first/'0.base',1),(diag/'0.base',1),(diag/'warm-only',0)]:
        f = p/'scope.json'
        s = json.loads(f.read_bytes())
        a,b = s['before'],s['after']
        assert a['scope'] == b['scope'] and a['limits'] == b['limits'] == [1472<<20,1536<<20,0]
        assert s['status'] == status and b['events']['high']>0 and b['peak'] <= b['limits'][1]
        assert all(b['events'][k]==0 for k in ('max','oom','oom_kill'))
        receipts[str(p.relative_to(first.parent))] = dict(scope=b['scope'],peak=b['peak'],high=b['events']['high'],
                                                          sha256=sha256(f.read_bytes()).hexdigest())
    assert len({x['scope'] for x in receipts.values()}) == 3
    left=(first/'0.base/scores.f32').read_bytes();right=(diag/'0.base/scores.f32').read_bytes()
    assert len(left)==12*128_000 and len(right)==13*128_000 and right.startswith(left)
    return dict(**v,scopes=receipts,identical_incumbent_vectors=12,qualified_rows=0,timing_cells=0,
                prefix_sha256=sha256(left).hexdigest())


if __name__ == '__main__':
    if not __debug__: raise RuntimeError('require assertions')
    print(json.dumps(audit(*map(Path,sys.argv[1:])),sort_keys=True))
