"""Replay real four-layer graph evidence; do not substitute theoretical cache savings for reads."""
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
from joint_anchor import LAYERS,PAID,WIRE,bill

GPU='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'
def read(p):return json.loads(p.read_bytes())
def H(p):return sha256(p.read_bytes()).hexdigest()


def audit(root):
    assert (root/'joint.status').read_text()=='0\n'
    ref=Path(os.environ['FRAMED_REF']);layerroot=Path(os.environ['LAYER_ROOT'])
    assert H(ref/'generation.json')=='b7839517d17b3cc7dcf242a24dca9f7b8ea1a4916998291cb97f32f7626d504b'
    assert H(layerroot/'build.json')=='13fb3f10539d1ca177be4657622d56a13fa69e4a11cba6d1635b77944e00ac60'
    identities={x['layer']:x['raw'] for x in read(layerroot/'build.json')['records']}
    identities[16]='9e995abf8add044eca5979dbdb9cc6896cec4365c0bede4ec80e978618eacec9'
    original=read(ref/'generation.json');scopes=set();rows=[];tier_order=None
    for row in range(4):
        baseline=None;stock_files=None;non_target=None;record={}
        for arm in ('stock','joint'):
            d=root/f'row.{row}'/arm;framed=arm=='joint';r=read(d/'receipt.json')
            s=read(d/'scope.json');a,b=s['before'],s['after']
            assert s['status']==0 and a['scope']==b['scope'] not in scopes;scopes.add(b['scope'])
            assert a['limits']==b['limits']==[1472<<20,1536<<20,0] and 0<b['peak']<=1536<<20 and a['events']['high']==0
            assert not any(b['events'][k] for k in ('max','oom','oom_kill'))
            board=[l.split(', ') for l in (d/'board.csv').read_text().splitlines()]
            assert (d/'idle.txt').read_text().strip()==GPU+', 0, 0' and board and all(u==GPU and n.isdecimal() for u,n in board)
            peak=max(int(n) for _,n in board);assert not list(d.glob('*.kv.*'))
            tiers=r['tiers']
            if tier_order is None:tier_order=tiers
            assert tiers==tier_order and len(r['guests'])==9
            assert r['host_scratch']==48168960 and r['device_scratch']>=4096*14336*4 and r['aligned_staging']==((512<<10) if framed else 0)
            opened=set(map(Path,r['opened']))
            if not framed:
                stock_files=opened
                assert len(opened)==3 and {p.name for p in opened}=={'common.pack','coupled.pack','tail.pack'}
            else:
                folders=[Path(os.environ['PAID_ROOT']),*(layerroot/f'layer.{i}' for i in (4,14,26))]
                assert opened==stock_files|{folder/f for folder in folders for f in ('base.pack','low.pack')}
            scores=np.fromfile(d/'scores.f32','<f4').reshape(9,32000);assert np.isfinite(scores).all()
            gold=original['rows'][str(row)]['stock']
            assert H(d/'scores.f32')==gold['scores']==H(ref/f'row.{row}/stock/scores.f32')
            pred=scores.argmax(1).astype('<i8');assert sha256(pred.tobytes()).hexdigest()==gold['sequence_sha']
            steps=[json.loads(l) for l in (d/'steps.jsonl').read_text().splitlines()];assert len(steps)==9
            fixed=[json.loads(l) for l in (ref/f'row.{row}/stock/steps.jsonl').read_text().splitlines()]
            if not framed:baseline=steps;non_target=[]
            target_reads=target_h2d=other_reads=other_h2d=actual_guest=0
            for j,(v,old) in enumerate(zip(steps,fixed,strict=True)):
                assert v['j']==j and v['tiers']==tiers and v['consumed']==old['consumed_hash'] and v['hashes']==old['hashes']
                assert v['feedback']==old['feedback']==[int(pred[j-1]) if j else None,int(pred[j])]
                assert v['hashes'][0]==sha256(scores[j]).hexdigest() and v['local']==baseline[j]['local']
                assert set(v['local'])==set(map(str,LAYERS)) and all(len(pair)==2 for pair in v['local'].values())
                assert v['local']['16']==[old['input'],old['output']]
                expected=bill(tiers,j,framed)
                for key in ('ram','gpu','common','h2d'):assert v[key]==expected[key]
                assert v['loans']==([i for i in range(23,32) if not framed or i not in LAYERS] if j else [])
                assert [op['layer'] for op in v['ops']]==(list(LAYERS) if framed else [])
                for op in v['ops']:
                    assert op==dict(call=j,read=PAID,ops=129,full=True,hits=0,hit_bytes=0,cap=30<<20,
                                    retained=0,wire=identities[op['layer']],layer=op['layer'],h2d=WIRE)
                native_read=(tiers.count('transient') if j else 4)*WIRE
                native_h2d=((4-tiers.count('gpu')) if j else 4)*WIRE
                off=(v['common'][0]-(0 if framed else native_read),v['h2d'][0]-(0 if framed else native_h2d))
                if framed:assert tuple(non_target[j])==off
                else:non_target.append(off)
                other_reads+=off[0];other_h2d+=off[1]
                target_reads+=sum(o['read'] for o in v['ops']) if framed else native_read
                target_h2d+=sum(o['h2d'] for o in v['ops']) if framed else native_h2d
                observed,lower=r['guests'][j];assert observed>=lower==v['common'][0]+v['gates'][0]+expected['target_read']
                actual_guest+=observed
            record[arm]=dict(target_read=target_reads,target_h2d=target_h2d,off_target_common_read=other_reads,
                             off_target_common_h2d=other_h2d,guest=actual_guest,owned_gpu=steps[-1]['gpu'][0],
                             owned_ram=steps[-1]['ram'][0],board_mib=peak,host_peak=b['peak'],high=b['events']['high'])
        rows.append(record)
    return dict(tiers=tier_order,rows=rows,stock_exact=True,local_pairs=4*4*9,framed_reads=4*4*9*129,
                memory_gate=all(v['high']==0 and 0<v['board_mib']<=2560 for r in rows for v in r.values()))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(audit(Path.cwd()),sort_keys=True,allow_nan=False))
