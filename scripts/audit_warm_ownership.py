"""Replay two warm-only witnesses. No panel scores/clocks or candidate admission."""
from hashlib import sha256
import json
from pathlib import Path
from warm_ownership import release_deltas
from warm_runtime_attribution import transitions


def H(p): return sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_bytes())
def lines(p): return [json.loads(s) for s in p.read_text().splitlines()]


def audit(w):
    cq=w.parent;cl=cq.parent
    assert H(cq/'pressure.verified.json')=='7fa77cbd6fa6f1bdfcee9a94ed9e78885948eee853fd55083a1626f3d14146fe'
    assert H(cl/'report.json')=='2d0d4739bca65aa1fd65741afd7c3f9f2c51624b5a84659a489f3fd40a556a92'
    ref=cl/'base.0/worker.json'
    assert H(ref)==load(cl/'report.json')['cells']['base.0']['pins']['worker.json']
    warm=load(ref)['rows'][0];assert warm['row']==4 and warm['warm']
    rows=lines(w/'witness/ownership.jsonl')
    names=['before','embedding',*[f'layer-{i}' for i in range(32)],*[f'verified-{j}' for j in range(9)],
           'trim-live','drop-cache','trim-empty']
    assert [v['phase'] for v in rows]==names
    marks={x['phase']:x for x in rows}
    for j,step in enumerate(warm['steps']):
        x=marks[f'verified-{j}']
        assert x['hashes']==step['hashes'] and x['ram_bytes']==400490496 and x['entries']==29 and x['gpu_cache']==1073479680
        assert x['copy_calls']=={'0:bytearray':448,'1:bytearray':448}
        assert x['copy_bytes']=={'0:bytearray':1174405120,'1:bytearray':499122176}
        resident,interior=x['interior']
        assert resident==interior and 0<=400490496-resident<29*8192
    assert marks['trim-live']['interior']==marks['verified-8']['interior']
    assert all(v['entries']==0 for v in rows[-2:]) and all(v['gpu_cache']==1073479680 for v in rows[-3:])
    pressure=next(v for v in rows if v['high'])
    first=next(v for v in rows if v['ram_bytes'])
    probes=lines(w/'runtime/runtime.jsonl');diffs=transitions(probes)
    # The second worker was stopped by the old independent warm oracle after nine checks.
    ph=lines(w/'runtime/warm-phases.jsonl')
    assert [v['phase'] for v in ph]==['python entry','imported incumbent','warm model built, before first forward',
                                       *['verified warm step '+str(i) for i in range(9)],'after warm unwound']
    scopes={}
    for tag in ('runtime','witness'):
        s=load(w/tag/'scope.json');a,b=s['before'],s['after']
        assert s['status']==0 and a['limits']==b['limits']==[1472<<20,1536<<20,0]
        assert a['scope']==b['scope'] and b['peak']<=b['limits'][1] and not any(b['events'][k] for k in ('max','oom','oom_kill'))
        scopes[tag]=[b['scope'],b['peak'],b['events']['high']]
    assert scopes['runtime'][0]!=scopes['witness'][0] and all(x['scope']==scopes['runtime'][0] for x in ph)
    samples=[line.split(', ') for line in (w/'witness/board.csv').read_text().splitlines()]
    assert samples and all(u=='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8' and n.isdecimal() for u,n in samples)
    board=max(int(n) for _,n in samples);assert 0<board<=2560
    return dict(first_high=pressure['phase'],ram_at_first_high=pressure['ram_bytes'],first_fill=first['phase'],
                rss_prefill=marks['verified-0']['anon']-marks['before']['anon'],resident=marks['verified-0']['interior'][0],
                cache_bytes=marks['verified-0']['ram_bytes'],rss_returned=release_deltas(rows[-4:]),board=board,
                scopes=scopes,first_layer_rss_growth=probes[-1]['anon']-probes[0]['anon'],top=diffs[:5])


if __name__=='__main__':
    if not __debug__: raise RuntimeError('require assertions')
    print(json.dumps(audit(Path.cwd()),sort_keys=True))
