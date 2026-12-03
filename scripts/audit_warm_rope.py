"""Match full warm vectors, original packet bill, and charged host peaks for each pair."""
from hashlib import sha256
import json
from pathlib import Path
from rope_resource_gate import qualifies
from rope_window import validate_table


def H(p):return sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())


def audit(w):
    cl=w.parent.parent
    assert H(w/'attribution.json')=='aad435b5eb85194f9f7c87ed4cb2b03e73a6a2ed8eeac9f013a01de7333d0f7e'
    assert H(cl/'report.json')=='2d0d4739bca65aa1fd65741afd7c3f9f2c51624b5a84659a489f3fd40a556a92'
    old=cl/'base.0';pins=load(cl/'report.json')['cells']['base.0']['pins']
    assert H(old/'worker.json')==pins['worker.json'] and H(old/'scores.f32')==pins['scores.f32']
    warm=load(old/'worker.json')['rows'][0];assert warm['warm'] and warm['row']==4
    with (old/'scores.f32').open('rb') as f:fp=sha256(f.read(9*128000)).hexdigest()
    oracle=[s['hashes'] for s in warm['steps']]
    bill=[[s['common'],s['gates'],s['projection_h2d']] for s in warm['steps']]
    prep=w/'rope-prep';p=load(prep/'prep.json')
    validate_table((prep/'rope.f32').read_bytes(),p['table'])
    assert p['bytes']==262144 and p['rows']==256 and p['compared_windows']==[256,16]
    scopes=set()
    def scoped(folder):
        s=load(folder/'scope.json');a,b=s['before'],s['after']
        assert s['status']==0 and a['scope']==b['scope'] not in scopes
        scopes.add(b['scope'])
        assert a['limits']==b['limits']==[1472<<20,1536<<20,0] and 0<b['peak']<=1536<<20
        assert not any(b['events'][k] for k in ('max','oom','oom_kill')) and not a['events']['high']
        samples=[line.split(', ') for line in (folder/'board.csv').read_text().splitlines()]
        assert samples and all(u=='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8' and n.isdecimal() for u,n in samples)
        board=max(int(n) for _,n in samples);assert 0<board<=2560
        return dict(scope=b['scope'],peak=b['peak'],high=b['events']['high'],board=board)
    preparation=scoped(prep);assert preparation['scope']==p['scope']
    arms={'base':[],'table':[]}
    for mode,j in (('base',0),('table',0),('table',1),('base',1)):
        folder=w/f'rope-{mode}.{j}';r=load(folder/'warm.json')
        assert r['mode']==mode and r['row']==4 and r['hashes']==oracle and r['pack_bill']==bill
        assert (folder/'scores.f32').stat().st_size==9*128000 and H(folder/'scores.f32')==fp
        cost=[r[k] for k in ('extra_h2d','extra_d2h','hits','fallback')]
        assert cost==([262144,448,9,0] if mode=='table' else [0]*4)
        assert r['table']==(p['table'] if mode=='table' else None)
        excess=[v-x[0][0]-x[1][0] for v,x in zip(r['guest_observed'],bill,strict=True)]
        assert len(excess)==9 and min(excess)>=0
        arms[mode].append(dict(**scoped(folder),extra_warm_guest=sum(excess),extra_h2d=cost[0],extra_d2h=cost[1]))
    return dict(prep=preparation,table=p['table'],dimensions=[2,256,128],scores=fp,arms=arms,
                pass_resource=qualifies(*[[(r['peak'],r['high']) for r in arms[k]] for k in ('base','table')]))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(audit(Path.cwd()),sort_keys=True,allow_nan=False))
