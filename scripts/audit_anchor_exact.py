"""Independent replay of four real cold-exact scopes; reject missing rows, bytes or tensors."""
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
from anchor_exact_source import GREEDY_PINS,SOURCE

GPU='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'


def read(p):return json.loads(p.read_bytes())
def digest(p):return sha256(p.read_bytes()).hexdigest()


def audit():
    root=Path.cwd();ref=Path(os.environ['FRAMED_REF']);paid=Path(os.environ['PAID_ROOT'])
    assert (root/'exact.status').read_text()=='0\n'
    assert digest(ref/'generation.json')=='b7839517d17b3cc7dcf242a24dca9f7b8ea1a4916998291cb97f32f7626d504b'
    gold=read(ref/'generation.json');assert gold['control'] and gold['exact']['full']==4
    records=[];seen=set()
    for row in range(4):
        d=root/f'row.{row}';o=ref/f'row.{row}/full';assert digest(o/'steps.jsonl')==GREEDY_PINS[row]
        scope=read(d/'scope.json');a,b=scope['before'],scope['after']
        assert scope['status']==0 and a['scope']==b['scope'] not in seen;seen.add(b['scope'])
        assert a['limits']==b['limits']==[1472<<20,1536<<20,0] and 0<b['peak']<=1536<<20
        assert a['events']['high']==0 and not any(b['events'][k] for k in ('max','oom','oom_kill'))
        assert (d/'idle.txt').read_text().strip()==GPU+', 0, 0'
        board=[line.split(', ') for line in (d/'board.csv').read_text().splitlines()]
        assert board and all(u==GPU and n.isdecimal() for u,n in board);peak=max(int(n) for _,n in board)
        opened={Path(p) for p in read(d/'sources.json')}
        assert {p.name for p in opened}=={'coupled.pack','common.pack','tail.pack','base.pack','low.pack'} and len(opened)==5
        assert {paid/'base.pack',paid/'low.pack'}<=opened
        scores=np.fromfile(d/'scores.f32','<f4').reshape(9,32000);assert np.isfinite(scores).all()
        assert digest(d/'scores.f32')==gold['rows'][str(row)]['full']['scores']==digest(o/'scores.f32')
        pred=scores.argmax(1).astype('<i8')
        assert sha256(pred.tobytes()).hexdigest()==gold['rows'][str(row)]['stock']['sequence_sha']
        steps=[json.loads(s) for s in (d/'steps.jsonl').read_text().splitlines()]
        prior=[json.loads(s) for s in (o/'steps.jsonl').read_text().splitlines()]
        assert len(steps)==len(prior)==9 and not list(d.glob('*.kv.*'))
        calls=0
        for j,(now,old) in enumerate(zip(steps,prior,strict=True)):
            for key in ('input','output','feedback','next_same','consumed_hash','hashes','ram','common','common_h2d'):
                assert now[key]==old[key]
            assert now['j']==j and now['next_same'] and now['feedback']==[int(pred[j-1]) if j else None,int(pred[j])]
            assert now['hashes'][0]==sha256(scores[j]).hexdigest() and now['output']==digest(d/f'{j}.y.f32')
            assert now['ram']==367460352 and len(now['ops'])==(1 if j else 2)
            for op in now['ops']:
                assert op==dict(call=calls,read=31338496,ops=129,full=True,hits=0,hit_bytes=0,cap=30<<20,
                                retained=0,wire=SOURCE,weight_h2d=33030144)
                calls+=1
        assert calls==10
        records.append(dict(row=row,calls=calls,reads=calls*31338496,h2d=calls*33030144,read_ops=calls*129,
                            sequence=sha256(pred.tobytes()).hexdigest(),scores=digest(d/'scores.f32'),
                            host_peak=b['peak'],high=b['events']['high'],board_mib=peak))
    return dict(records=records,exact=True,resource_pass=all(r['high']==0 and 0<r['board_mib']<=2560 for r in records))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(audit(),sort_keys=True,allow_nan=False))
