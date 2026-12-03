"""Offline replay of the one-projection Mistral test, using only hashes/scalars for KV."""
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from prefix_projection import DEMAND, PREP, SCHEDULE, verify_io


GPU = 'GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def floats(path, shape, expected):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == expected
    values = np.frombuffer(raw, '<f4').reshape(shape)
    assert np.isfinite(values).all()
    return values


def audit(root, pkg, control):
    assert (root/'consume.status').read_text() == '0\n'
    assert digest(pkg/'prepare.json') == PREP
    prep = read(pkg/'prepare.json')
    assert digest(pkg/'weights/demand.sha256') == prep['demand'] == DEMAND
    assert digest(pkg/'weights/manifest.json') == prep['manifest']
    assert digest(control/'projection.jsonl') == prep['reference']
    ref = rows(control/'projection.jsonl')
    gold = [floats(pkg/f'oracle.{p}.f32',(24,4096),h) for p,h in enumerate(prep['oracle'])]
    q4 = np.concatenate([floats(control/f'{j}.y.f32',(-1,4096),r['output']) for j,r in enumerate(ref)])
    norm = lambda x: np.linalg.norm(x.astype(np.float64))
    rel = {name:float(norm(v.astype(np.float64)-gold[0])/norm(gold[0]))
           for name,v in zip(('W2','W4','W6','W8','Q4_K'),[*gold[1:],q4],strict=True)}
    kval = read(root/'ram-kv.json')
    assert kval['swap']==0 and kval['reference_bytes']==47185920 and 0<kval['peak']<=300<<20
    qual = rows(pkg/'qualify/cases.jsonl')
    assert [r['prefix'] for r in qual]==[1,2,3,4]
    for r in qual:
        verify_io(r['io'],r['prefix']);assert r['close']
    scopes={kval['scope']}; arms={}; saved={}
    for arm in ('oracle','native.0','native.1'):
        d=root/arm
        assert not list(d.glob('*.kv.f32')) and not list((pkg/arm).glob('*.kv.f32'))
        s=read(d/'scope.json'); a,b=s['before'],s['after']
        assert s['status']==0 and a['scope']==b['scope'] not in scopes
        scopes.add(b['scope'])
        assert a['limits']==b['limits']==[1472<<20,1536<<20,0] and 0<b['peak']<=1536<<20
        assert a['events']['high']==0 and not any(b['events'][k] for k in ('max','oom','oom_kill'))
        sample=[line.split(', ') for line in (d/'board.csv').read_text().splitlines()]
        assert sample and all(uuid==GPU and mb.isdecimal() for uuid,mb in sample)
        board=max(int(mb) for _,mb in sample)
        assert (d/'idle.txt').read_text().strip()==f'{GPU}, 0, 0'
        log=rows(d/'local.jsonl')
        scorefile=(d/'scores.f32').read_bytes()
        scores=np.frombuffer(scorefile,'<f4').reshape(9,32000)
        assert np.isfinite(scores).all()
        if arm=='oracle':base=scores
        peak_proj=0.; ncall=0; bill=0; packets=0; h2d=0; checks=[]
        for j,(r,p,k) in enumerate(zip(log,SCHEDULE,kval['arms'][arm],strict=True)):
            assert r['j']==j and r['p']==p and r['next_same'] and r['input']==ref[j]['input']
            assert r['hashes']==[sha256(scores[j]).hexdigest(),k['digest']]
            at=15+j if j else 0
            y=floats(d/f'{j}.y.f32',(-1,4096),r['output'])
            target=gold[p][at:at+(1 if j else 16)]
            assert y.shape==target.shape and len(r['io'])==(0 if arm=='oracle' else (1 if j else 2))
            peak_proj=max(peak_proj,float(np.max(np.abs(y-target))))
            checks.append(bool(np.allclose(y,target,atol=2e-4,rtol=2e-4)) and k['upstream'] and k['close'])
            for op in r['io']:
                verify_io(op,p)
                assert op['ssd_logical']==op['weight_h2d']==p*15598848
                ncall+=1;bill+=op['ssd_physical'];packets+=op['chunks'];h2d+=op['weight_h2d']
        assert (ncall,bill,packets,h2d)==((0,0,0,0) if arm=='oracle' else (10,23*15728640,23*64,23*15598848))
        hashes=[(r['output'],*r['hashes']) for r in log]
        saved[arm]=hashes
        arms[arm]=dict(projection_max_abs=peak_proj, score_max_abs=float(np.max(np.abs(scores-base))),
                       score_close=bool(np.allclose(scores,base,atol=.002,rtol=.002)),
                       greedy_agree=int((np.argmax(scores,axis=1)==np.argmax(base,axis=1)).sum()),
                       kv_max_abs=max(k['max_abs'] for k in kval['arms'][arm]),
                       projection_and_kv_steps_passed=sum(checks),scope=b['scope'],high=b['events']['high'],
                       host_peak=b['peak'],board_mib=board,calls=ncall,aligned_read=bill,packets=packets,
                       weight_h2d=h2d,ledger=digest(d/'local.jsonl'),scores=sha256(scorefile).hexdigest())
    repeat=(saved['native.0']==saved['native.1'] and arms['native.0']['ledger']==arms['native.1']['ledger'])
    return dict(numeric_pass=repeat and all(v['score_close'] and v['greedy_agree']==9 and
                    v['projection_and_kv_steps_passed']==9 for v in arms.values()),exact_repeats=repeat,
                resource_pass=all(v['high']==0 and 0<v['board_mib']<=2560 for v in arms.values()),
                arms=arms, relative_l2=rel, qualify_max_abs=[r['absmax'] for r in qual],
                observer=digest(root/'ram-kv.json'),prepare=PREP,source=digest(root/'live-source.sha256'))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(audit(Path.cwd(),Path(os.environ['PKG']),Path(os.environ['CONTROL'])),sort_keys=True,allow_nan=False))
