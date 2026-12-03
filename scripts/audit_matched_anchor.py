"""Audit matched cache hits, actual transfers, exact local/whole outputs and traffic."""
import json
import os
from pathlib import Path
from audit_joint_anchor import GPU,H,read
from joint_anchor import LAYERS,PAID,WIRE,matched,check_scratch


def audit(root):
    assert (root/'matched.status').read_text()=='0\n'
    joint=Path(os.environ['JOINT_REF']);report=Path(os.environ['JOINT_REPORT']);assert H(report)==os.environ['JOINT_PIN']
    old=read(report);assert old['stock_exact'] and old['local_pairs']==144
    layer=Path(os.environ['LAYER_ROOT']);assert H(layer/'build.json')=='13fb3f10539d1ca177be4657622d56a13fa69e4a11cba6d1635b77944e00ac60'
    sources={x['layer']:x['raw'] for x in read(layer/'build.json')['records']}
    sources[16]='9e995abf8add044eca5979dbdb9cc6896cec4365c0bede4ec80e978618eacec9'
    tiers=old['tiers'];seen=set();rows=[]
    for row in range(4):
        d=root/f'row.{row}/matched';control=joint/f'row.{row}/stock'
        ref=old['rows'][row]['stock']
        arc=Path(os.environ['FRAMED_REF'])
        assert H(arc/'generation.json')=='b7839517d17b3cc7dcf242a24dca9f7b8ea1a4916998291cb97f32f7626d504b'
        assert H(d/'scores.f32')==H(control/'scores.f32')==read(arc/'generation.json')['rows'][str(row)]['stock']['scores']
        scope=read(d/'scope.json');a,b=scope['before'],scope['after']
        assert scope['status']==0 and a['scope']==b['scope'] not in seen;seen.add(b['scope'])
        assert a['limits']==b['limits']==[1472<<20,1536<<20,0] and 0<b['peak']<=1536<<20 and a['events']['high']==0
        assert not any(b['events'][k] for k in ('max','oom','oom_kill')) and not list(d.glob('*.kv.*'))
        board=[l.split(', ') for l in (d/'board.csv').read_text().splitlines()]
        assert (d/'idle.txt').read_text().strip()==GPU+', 0, 0' and board and all(u==GPU and n.isdecimal() for u,n in board)
        peak=max(int(n) for _,n in board)
        def steps(folder):return [json.loads(l) for l in (folder/'steps.jsonl').read_text().splitlines()]
        r=read(d/'receipt.json');baseline=read(control/'receipt.json');jr=read(joint/f'row.{row}/joint/receipt.json')
        check_scratch(r,'matched');check_scratch(baseline,'stock')
        assert r['opened']==jr['opened'] and r['host_scratch']==baseline['host_scratch']
        assert r['device_scratch']==baseline['device_scratch'] and r['aligned_staging']==512<<10 and r['tiers']==tiers
        trace=steps(d);stock=steps(control);assert len(trace)==len(stock)==len(r['guests'])==9
        owner=None;read_b=copy_b=other_r=other_h=guest=0;counts={i:0 for i in LAYERS}
        for j,(s,z) in enumerate(zip(trace,stock,strict=True)):
            assert all(s[k]==z[k] for k in ('j','local','consumed','feedback','hashes','ram','gpu','gates','h2d','loans','tiers'))
            want=matched(tiers,j);m=s['matched'];assert s['j']==j and s['ops']==[]
            assert [o['layer'] for o in m['reads']]==want['reads'] and m['copies']==[[i,WIRE] for i in want['copies']]
            if owner is None:owner=m['owned']
            assert owner==m['owned'] and set(owner)==set(map(str,LAYERS))
            for i,t in zip(LAYERS,tiers,strict=True):
                tag,ptr,n=owner[str(i)];assert tag==t
                assert (ptr is None and n==0) if tag=='transient' else (type(ptr)==int and ptr>0 and n==WIRE)
            for op in m['reads']:
                i=op['layer'];assert op==dict(layer=i,call=counts[i],wire=sources[i],read=PAID,ops=129,full=True,
                                             hits=0,hit_bytes=0,cap=30<<20,retained=0)
                counts[i]+=1;read_b+=op['read']
            copy_b+=sum(n for _,n in m['copies'])
            assert s['common']==want['common'] and s['h2d']==want['h2d']
            other_r+=s['common'][0];other_h+=s['h2d'][0]-want['target_h2d']
            actual,lower=r['guests'][j];assert actual>=lower==s['common'][0]+s['gates'][0]+want['target_read'];guest+=actual
        assert read_b<ref['target_read'] and copy_b==ref['target_h2d']
        assert other_r==ref['off_target_common_read'] and other_h==ref['off_target_common_h2d']
        assert trace[-1]['ram'][0]==ref['owned_ram'] and trace[-1]['gpu'][0]==ref['owned_gpu']
        rows.append(dict(row=row,per_target_misses=counts,target_read=read_b,target_saved=ref['target_read']-read_b,
                         target_h2d=copy_b,owned_ram=ref['owned_ram'],owned_gpu=ref['owned_gpu'],guest=guest,
                         host_peak=b['peak'],high=b['events']['high'],board_mib=peak))
    return dict(rows=rows,mechanism=True,memory_gate=all(not r['high'] and 0<r['board_mib']<=2560 for r in rows))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(audit(Path.cwd()),sort_keys=True,allow_nan=False))
