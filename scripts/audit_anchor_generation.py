"""Audit genuine autoregressive feedback; after divergence, do not compare conditional errors."""
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
from anchor_feedback import comparable
from anchor_graph import expected_io
from audit_anchor_graph import ARMS,GPU,H,read


def audit(root):
    assert (root/'graph.status').read_text()=='0\n'
    panel=Path(os.environ['PANEL']);ids_file=Path(os.environ['I'])
    assert H(ids_file)=='420142e0abc4fdba309afab79d8eaef6000a9864701364ac601aab1439278c2f'
    assert H(panel/'report.json')=='0f7f8bf0828323988ab4cf22a3bbf7ded35783c04004aecae7429474fffdee78'
    ids=np.fromfile(ids_file,'<i8').reshape(64,64)
    result={};scopes=set()
    for row in range(4):
        rroot=root/f'row.{row}';obs=read(rroot/'kv.json')
        assert obs['swap']==0 and 0<obs['peak']<=300<<20 and obs['scope'] not in scopes;scopes.add(obs['scope'])
        ctrl=panel/f'row.{row}'/'panel.json';assert H(ctrl)==read(panel/'report.json')['records'][row]['panel']
        prompt=read(ctrl)['steps'][0];data={}
        for arm in ARMS:
            d=rroot/arm;s=read(d/'scope.json');a,b=s['before'],s['after']
            assert s['status']==0 and a['scope']==b['scope'] not in scopes;scopes.add(b['scope'])
            assert a['limits']==b['limits']==[1472<<20,1536<<20,0] and 0<b['peak']<=1536<<20
            assert not any(b['events'][k] for k in ('max','oom','oom_kill'))
            board=[l.split(', ') for l in (d/'board.csv').read_text().splitlines()]
            assert board and all(u==GPU and n.isdecimal() for u,n in board) and (d/'idle.txt').read_text().strip()==GPU+', 0, 0'
            sources=read(d/'sources.json');assert {Path(p).name for p in sources}==({'coupled.pack','common.pack','tail.pack'} |
                     (set() if arm=='stock' else {'base.pack','low.pack'}))
            scores=np.fromfile(d/'scores.f32','<f4').reshape(9,32000);assert np.isfinite(scores).all()
            pred=scores.argmax(1).tolist()
            log=[json.loads(l) for l in (d/'steps.jsonl').read_text().splitlines()]
            kv=obs['arms'][arm];assert len(log)==len(kv)==9 and not list(d.glob('*.kv.*'))
            if arm=='stock':base=scores;original=pred;stocklog=log
            prefix,common=comparable(original,pred)
            if arm=='stock':assert log[0]['hashes']==prompt['hashes'] and log[0]['output']==prompt['output']
            call=read_bytes=weight_h2d=hits=0;local_max=0.;local_ok=True
            for j,(r,k) in enumerate(zip(log,kv,strict=True)):
                z=None if not j else pred[j-1]
                assert r['next_same'] and r['j']==j and r['feedback']==[z,pred[j]]
                tokens=ids[row,:16] if j==0 else np.array([z],dtype='<i8')
                assert r['consumed_hash']==sha256(tokens.tobytes()).hexdigest()
                assert r['hashes']==[sha256(scores[j]).hexdigest(),k['hash']]
                assert H(d/f'{j}.y.f32')==r['output']
                if not j:assert r['input']==prompt['input']
                if j<common:
                    assert r['input']==stocklog[j]['input'] and k['upstream']
                    if arm=='full' or (arm=='warm' and j):
                        y=np.fromfile(d/f'{j}.y.f32','<f4')
                        ref=np.fromfile(rroot/'stock'/f'{j}.y.f32','<f4')
                        assert y.shape==ref.shape==( (1 if j else 16)*4096, )
                        local_ok &= bool(np.allclose(y,ref,rtol=2e-4,atol=2e-4))
                        local_max=max(local_max,float(np.abs(y-ref).max()))
                if arm!='stock':
                    assert len(r['ops'])==(1 if j else 2) and r['ram']==367460352
                    for op in r['ops']:
                        price,n,h,exact=expected_io(arm,call)
                        assert (op['read'],op['ops'],op['hits'],op['full'])==(price,n,h,exact)
                        assert op['hit_bytes']==h*217088 and op['weight_h2d']==33030144 and op['retained']==868352
                        assert price<=op['cap']==(45 if arm=='full' and not call else 30)<<20 and op['call']==call
                        if exact:assert op['wire']=='9e995abf8add044eca5979dbdb9cc6896cec4365c0bede4ec80e978618eacec9'
                        call+=1;read_bytes+=price;weight_h2d+=op['weight_h2d'];hits+=h
            assert arm=='stock' or call==10
            delta=scores[:common].astype(np.float64)-base[:common]
            data[arm]=dict(prefix=prefix,comparable=common,first_mismatch=None if prefix==9 else prefix+1,
                    sequence_sha=sha256(np.array(pred,'<i8').tobytes()).hexdigest(),scores=H(d/'scores.f32'),
                    local_close=local_ok,local_max=local_max,score_max=float(np.abs(delta).max()),
                    score_rms=float(np.square(delta).mean()**.5),
                    score_close=bool(np.allclose(scores[:common],base[:common],rtol=.002,atol=.002)),
                    kv_max=max(k['max_abs'] for k in kv[:common]),kv_close=all(k['close'] for k in kv[:common]),
                    host_peak=b['peak'],high=b['events']['high'],board=max(int(n) for _,n in board),
                    reads=read_bytes,weight_h2d=weight_h2d,hits=hits)
        result[row]=data
    return dict(rows=result,control=all(c['full']['prefix']==9 and c['full']['score_close'] and c['full']['kv_close'] and
                    c['full']['local_close'] for c in result.values()),warm_local=all(c['warm']['local_close'] for c in result.values()),
                exact={arm:sum(c[arm]['prefix']==9 for c in result.values()) for arm in ARMS},
                resource_pass=all(not a['high'] and 0<a['board']<=2560 for rr in result.values() for a in rr.values()))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(audit(Path.cwd()),sort_keys=True,allow_nan=False))
