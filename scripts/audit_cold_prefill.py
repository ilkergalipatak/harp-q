"""Same-run direct extent, admission and device witness for all 32 cold downs."""
import json
import os
from pathlib import Path
from audit_down_loan import H,load,jsonl,INDEX,SEALS,layout,extents,guarded_window,device_totals,compare_reads
from default_ticket_panel import cell
from cold_down_screen import cost
from down_window import identify
from prefill_ownership import chain,post_copy
from thin_packed import placement


def audit(root,pc):
    p=root/'probe';old=pc/'w.early'
    assert H(pc/'cold-down.json')=='8619e65e83f5c0ce9c6866e6b96a59e5bee136184f1de6fdd46645ae68282d4e'
    screen=load(pc/'cold-down.json');assert screen['qualifies'] and H(pc/'report.json')==screen['parent']
    ref=load(pc/'report.json')['cells']['early.0'];w=load(pc/'witness.json')['arms']['early']
    assert H(pc/'witness.json')==screen['witness'] and H(old/'addresses.jsonl')==w['pins']['addresses.jsonl']
    assert H(old/'gpu.tsv')==w['pins']['gpu.tsv']
    ix=Path(os.environ['TWIN'])/'common.json';sp=Path(os.environ['DTH'])/'common-seals.json'
    assert H(ix)==INDEX and H(sp)==SEALS
    wire=layout();ix=load(ix);catalog=extents(ix['rows'],ix['size']);seals=load(sp)
    names=[f'model.layers.{l}.mlp.down_proj' for l in range(32)]
    down=[catalog[wire[n][0]] for n in names]
    q=cell(p,'early',0);assert q['scope'] not in (ref['scope'],w['scope'])
    addr=jsonl(p/'addresses.jsonl');baseline=jsonl(old/'addresses.jsonl')
    tr=jsonl(p/'temporal.jsonl');hist=jsonl(p/'prefill.jsonl')
    assert [h[0] for h in hist]==[4,40,41] and len(tr)==27 and len(addr)==len(baseline)==18
    def dma(directory,aa):
        with (directory/'gpu.tsv').open() as f:return device_totals([guarded_window(v[5],10_000_000) for v in aa],f)
    h2d=dma(p,addr);assert h2d==dma(old,baseline) and sum(h2d)==52876541952
    with (p/'gpu.tsv').open() as f:gpu=[(int(a),int(b),int(n),k) for a,b,n,k in (line.split() for line in f)]
    assert sum(k=='expand' and a<addr[0][5][0] for a,b,n,k in gpu)==4032
    worker=load(p/'worker.json');rows=[]
    for i,(entry,prior) in enumerate(zip(addr,baseline,strict=True)):
        row,j,s,e,reads,g=entry;assert [row,j]==prior[:2]==[40+i//9,i%9] and g[2:4]==[s,e]
        compare_reads(prior[4],reads,[],[])
        step=worker['rows'][1+i//9]['steps'][j]
        assert e-s==step['ns'] and sum(n for _,_,n in reads)==step['guest']
        assert h2d[i]==step['projection_h2d'][0]+step['gates'][0]
        if j:continue
        assert identify(reads,down,14,3735552)=={l:n for l,(_,n) in enumerate(down)}
        h=hist[1+i//9][1];hh={v['name']:v['io'][3] for v in h}
        assert len(hh)==len(h)==160
        assert [v['io'][2:] for v in h]==[[off,n] for k,off,n in reads if k=='common']
        gplan=placement(hh,hh,1024<<20);ram=placement([n for n in hh if n not in gplan],hh,384<<20)
        ev=[v for v in gpu if s<=v[0]<e]
        checks={(r,k):b for tag,r,k,a,b in tr[i+9] if tag=='verify'}
        assert len(checks)==1120 and len(gplan)==87 and len(ram)==29
        prev=s;layers=[];miss=[];spans=[]
        for index,v in enumerate(h):
            name=v['name'];a,b,off,n=v['io'];hs,he,seal=v['sha'];wire_name=wire[name][0]
            assert (off,n)==catalog[wire_name] and seal==seals[wire_name]
            assert prev<=v['begin']<=v['read']<=a<b<=hs<he<=v['verified']<=v['host_return']<=v['gpu_return']<=v['consumed']<=e
            tier='gpu' if name in gplan else 'host' if name in ram else 'transient'
            assert v['tier']==tier
            if name in names:
                l=len(layers);assert name==names[l]
                x,y=checks[l*112,0],checks[l*112+104,1]
                assert prev<=x<y<=v['begin'] and v['gpu_return']<=v['edge_start']<v['launch']<v['consumed']
                kind,expected,actual=v['out']
                assert kind==ix['rows'][wire_name][3] and expected==actual and len(bytes.fromhex(actual))==8
                assert v['launch']<=v['fenced']<=v['post_begin']<v['consumed']
                next_read=h[index+1]['read'] if index+1<len(h) else e
                try:
                    _,_,finish=chain(ev,v['verified'],v['edge_start'],v['launch'],v['consumed'],n)
                    post_copy(ev,finish,v['post_begin'],next_read)
                except ValueError:miss.append(l)
                spans.append((l,v['verified']-v['read'],x,y,l not in miss))
                layers.append([l,tier,n,b-a,he-hs,v['verified']-v['read'],y-x])
            prev=v['consumed']
        sec,dec=ref['data'][str(row)];base=sec*1e9-sum(dec)*1e6
        perturb=100*((e-s)/base-1)
        rows.append(dict(row=row,miss=miss,layers=layers,perturb_pct=perturb,
                         **cost(spans,sec*1e9,False)))
    qualifies=all(r['qualifies'] and abs(r['perturb_pct'])<=10 for r in rows)
    return dict(parent=screen['parent'],prior_screen=H(pc/'cold-down.json'),rows=rows,
                qualifies=qualifies and not(q['host']['high_events'] or q['host']['max_events']),
                host=q['host'],board=q['board'],scope=q['scope'],h2d=sum(h2d),bills=q['bills'],
                pins=dict(q['pins'],**{n:H(p/n) for n in ('prefill.jsonl','gpu.tsv','addresses.jsonl','temporal.jsonl','tickets.jsonl','loans.jsonl')}))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(audit(Path.cwd(),Path(os.environ['PC'])),sort_keys=True,allow_nan=False))
