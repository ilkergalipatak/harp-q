"""Replay every score, projection, expense, and swap-free KV receipt; no raw KV on disk."""
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
from anchor_graph import expected_io


GPU='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'
ARMS=('stock','full','partial','warm')


def H(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())


def audit(root,rows,final=True):
    if final:assert (root/'graph.status').read_text()=='0\n' and rows==list(range(4))
    panel=Path(os.environ['PANEL']);assert H(panel/'report.json')=='0f7f8bf0828323988ab4cf22a3bbf7ded35783c04004aecae7429474fffdee78'
    exp=root/'expected'
    assert H(exp/'index.json')=='8123885c880a0acf5852a33f8ecf118cfe7baef4bbcc6d13c1c0fcca415ca18c'
    ids_file=Path(os.environ['I']);assert H(ids_file)=='420142e0abc4fdba309afab79d8eaef6000a9864701364ac601aab1439278c2f'
    ids=np.fromfile(ids_file,'<i8').reshape(64,64)
    pins=read(exp/'index.json');scopes=set();results={};wires=set()
    for row in rows:
        path=root/f'row.{row}';p=panel/f'row.{row}'
        assert H(p/'panel.json')==read(panel/'report.json')['records'][row]['panel']
        controls=read(p/'panel.json')['steps']
        gold={}
        for name in ('partial','full'):
            f=exp/f'{row}.{name}.f32';assert H(f)==pins[f.name]
            gold[name]=np.fromfile(f,'<f4').reshape(24,4096)
        observer=read(path/'kv.json');assert observer['scope'] not in scopes and observer['swap']==0 and 0<observer['peak']<=300<<20
        scopes.add(observer['scope'])
        rr={};basis=None
        for arm in ARMS:
            d=path/arm;s=read(d/'scope.json');a,b=s['before'],s['after']
            assert a['scope']==b['scope'] not in scopes and s['status']==0;scopes.add(a['scope'])
            assert a['limits']==b['limits']==[1472<<20,1536<<20,0] and 0<b['peak']<=1536<<20
            assert not a['events']['high'] and not any(b['events'][k] for k in ('max','oom','oom_kill'))
            board=[l.split(', ') for l in (d/'board.csv').read_text().splitlines()]
            assert (d/'idle.txt').read_text().strip()==GPU+', 0, 0' and board and all(u==GPU and n.isdecimal() for u,n in board)
            scores=np.fromfile(d/'scores.f32','<f4').reshape(9,32000);assert np.isfinite(scores).all()
            if arm=='stock':basis=scores; assert H(d/'scores.f32')==H(p/'scores.f32')
            delta=scores.astype(np.float64)-basis; greed=scores.argmax(1)==basis.argmax(1)
            pos=np.arange(9);labels=ids[row,16:25]
            def nll(y):return np.logaddexp.reduce(y.astype(np.float64),axis=1)-y[pos,labels]
            nll_diff=nll(scores)-nll(basis)
            log=[json.loads(l) for l in (d/'steps.jsonl').read_text().splitlines()]
            kv=observer['arms'][arm];assert len(kv)==len(log)==9 and not list(d.glob('*.kv.*'))
            call=paid=h2d=hits=0;local=0.;stock_delta=[];local_ok=True
            for j,r in enumerate(log):
                assert r['j']==j and r['next_same'] and r['input']==controls[j]['input']
                assert r['hashes']==[sha256(scores[j]).hexdigest(),kv[j]['hash']]
                assert kv[j]['upstream']
                if arm=='stock':assert r['hashes']==controls[j]['hashes']
                f=d/f'{j}.y.f32';assert H(f)==r['output']
                y=np.fromfile(f,'<f4').reshape(1 if j else 16,4096)
                stock=np.fromfile(p/f'{j}.y.f32','<f4').reshape(y.shape)
                stock_delta.append(float(np.abs(y-stock).max()))
                if arm=='stock':assert r['output']==controls[j]['output'];continue
                assert r['ram']==367460352 and r['common']==([597491712,44] if j else [2038431744,159])
                assert r['common_h2d']==([964952064,72] if j else [2038431744,159])
                assert len(r['ops'])==(1 if j else 2)
                for side,op in enumerate(r['ops']):
                    n=1 if j else 8;i=15+j if j else side*8;within=0 if j else side*8
                    cost,ops,nh,full=expected_io(arm,call)
                    assert (op['read'],op['ops'],op['hits'],op['full'])==(cost,ops,nh,full)
                    assert op['call']==call and cost<=op['cap']==(45 if arm=='full' and not call else 30)<<20
                    assert op['hit_bytes']==nh*217088 and op['retained']==868352 and op['weight_h2d']==33030144
                    if full:assert op['wire']=='9e995abf8add044eca5979dbdb9cc6896cec4365c0bede4ec80e978618eacec9'
                    else:wires.add(op['wire'])
                    test=y[within:within+n];ref=gold['full' if full else 'partial'][i:i+n]
                    local=max(local,float(np.abs(test-ref).max()))
                    local_ok &= bool(np.allclose(test,ref,atol=2e-4,rtol=2e-4))
                    paid+=cost;h2d+=op['weight_h2d'];hits+=nh;call+=1
            assert arm=='stock' or call==10
            total=sum(k['sse'][0] for k in kv[1:])
            newest=sum(k['sse'][2] for k in kv[1:])
            rr[arm]=dict(scope=b['scope'],high=b['events']['high'],board_mib=max(int(n) for _,n in board),
                host_peak=b['peak'],read=paid,h2d=h2d,hits=hits,score_digest=H(d/'scores.f32'),
                local_close=local_ok,local_abs=local,local_vs_stock=stock_delta,
                score_rms=float(np.sqrt(np.square(delta[1:]).mean())),score_abs=float(np.abs(delta).max()),
                step_rms=np.sqrt(np.square(delta).mean(1)).tolist(),nll_change=nll_diff.tolist(),
                score_close=bool(np.allclose(scores,basis,rtol=.002,atol=.002)),greedy=greed.tolist(),
                kv_abs=max(k['max_abs'] for k in kv),kv_close=all(k['close'] for k in kv),
                newest_kv_rms=(newest/(8*65536))**.5,all_decode_kv_rms=(total/(sum(range(17,25))*65536))**.5,
                kv_cold_sse=[k['sse'][1] for k in kv],kv_last_sse=[k['sse'][2] for k in kv])
        results[row]=rr
    assert len(wires)==1
    numeric=all(all(x['local_close'] for x in r.values()) and r['full']['score_close'] and r['full']['kv_close']
                and all(r['full']['greedy']) for r in results.values())
    directional=all(r['warm']['score_rms']<r['partial']['score_rms'] and
                    r['warm']['newest_kv_rms']<r['partial']['newest_kv_rms'] for r in results.values())
    def agreements(arm):return sum(sum(r[arm]['greedy'][1:]) for r in results.values())
    return dict(results=results,control_and_projection_pass=numeric,directional=directional and agreements('warm')>=agreements('partial'),
            resource_pass=all(not a['high'] and 0<a['board_mib']<=2560 for r in results.values() for a in r.values()),
            decode_greedy={arm:agreements(arm) for arm in ARMS},coarse_wire=next(iter(wires)))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(audit(Path.cwd(),list(range(4))),sort_keys=True,allow_nan=False))
