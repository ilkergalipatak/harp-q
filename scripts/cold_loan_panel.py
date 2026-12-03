"""Admit no cold scheduling clocks until extents, budgets and actual consumers match."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
import audit_middle_proof as panel
import default_ticket_panel as parent
from audit_down_loan import H,load,jsonl,guarded_window,device_totals,compare_reads
from prefill_ownership import chain,post_copy
from wave_device import join_device

ORACLE='c6fcac524a439c861983d65bf663fff41aa04bc29ca08fda80ab500a325218d7'


def cell(p,mode,b):
    q=parent.cell(p,'early',b);f=p/'cold-mode.json'
    assert load(f)==dict(mode=mode,counts=[] if mode=='base' else [32]*3,scope=q['scope'])
    assert not q['host']['high_events'] and not q['host']['max_events']
    q['pins']['cold']=H(f);return q


def witness():
    ox=Path(os.environ['OX']);assert H(ox/'report.json')==ORACLE
    proof=load(ox/'report.json');assert proof['qualifies'];ref=ox/'probe'
    for n in ('prefill.jsonl','addresses.jsonl','tickets.jsonl','loans.jsonl'):
        assert H(ref/n)==proof['pins'][n]
    old=jsonl(ref/'addresses.jsonl');cold=jsonl(ref/'prefill.jsonl')
    original_tickets=jsonl(ref/'tickets.jsonl');original_loans=jsonl(ref/'loans.jsonl')
    scopes={proof['scope']};arms={}
    for m in ('serial','early'):
        p=Path('w.'+m);q=cell(p,m,0);assert q['scope'] not in scopes;scopes.add(q['scope'])
        aa=jsonl(p/'addresses.jsonl');work=load(p/'worker.json')
        pref=jsonl(p/'cold.jsonl');tt=jsonl(p/'temporal.jsonl');kk=jsonl(p/'tickets.jsonl');ll=jsonl(p/'loans.jsonl')
        assert len(aa)==len(old)==18 and len(tt)==len(kk)==len(ll)==27
        assert [(r,k) for r,k,_,_ in pref]==[(4,0),(40,9),(41,18)]
        with (p/'gpu.tsv').open() as f:dma=device_totals([guarded_window(r[5],10_000_000) for r in aa],f)
        with (p/'gpu.tsv').open() as f:gpu=[(int(a),int(b),int(n),k) for a,b,n,k in (line.split() for line in f)]
        assert sum(k=='expand' and a<aa[0][5][0] for a,b,n,k in gpu)==4032
        assert sum(dma)==proof['h2d'];rows=[]
        for i,(a,orig) in enumerate(zip(aa,old,strict=True)):
            row,j,s,e,reads,g=a;assert [row,j]==orig[:2]==[40+i//9,i%9] and g[2:4]==[s,e]
            compare_reads(orig[4],reads,[],[])
            step=work['rows'][i//9+1]['steps'][j]
            assert dma[i]==step['gates'][0]+step['projection_h2d'][0] and e-s==step['ns'] and step['guest']==sum(v[2] for v in reads)
            events=[v for v in gpu if s<=v[0]<e]
            join_device(events,4<=j<=6)
            epoch=i+9
            assert kk[epoch][0]==ll[epoch][0]==epoch
            assert [(v['row'],v['off'],v['size']) for v in kk[epoch][1]]==[(v['row'],v['off'],v['size']) for v in original_tickets[epoch][1]]
            assert [v['key'] for v in ll[epoch][1]]==[v['key'] for v in original_loans[epoch][1]]
            if j:continue
            h,k,recs,others=pref[i//9+1];assert (h,k)==(row,epoch) and len(recs)==32
            originals=cold[1+i//9][1];reg={v['name']:v for v in originals}
            assert len(reg)==160 and [name for name,_ in others]==[n for n in reg if not n.endswith('.mlp.down_proj')]
            timeline=sorted([(tm,n) for n,tm in others]+[(z['start'],z['key'][2]) for z in recs])
            assert [n for _,n in timeline]==list(reg)
            assert [reg[n]['io'][2:] for _,n in timeline]==[[off,z] for kind,off,z in reads if kind=='common']
            proof_end={(r,k):b for tag,r,k,a,b in tt[epoch] if tag=='verify'}
            assert len(proof_end)==1120;early=ready=covered=owned=wait=service=disk=0;miss=[]
            for l,r in enumerate(recs):
                n=f'model.layers.{l}.mlp.down_proj';v=reg[n];off,z=v['io'][2:];ds,de,off1,z1=r['io']
                assert r['key']==[epoch,l,n,off,z,v['sha'][2],epoch*32+l] and (off,z)==(off1,z1)
                assert r['tier']==v['tier'] and r['out']==v['out']
                op,st,en,dem,jo,ad,ed,launch,post,rel=[r[k] for k in ('trigger','start','verified','demand','joined','admitted','edge_start','launch','post_begin','released')]
                assert s<=proof_end[l*112,0]<=op<=st<=ds<de<=en<=jo<=ad<=ed<launch<post<rel<=e
                assert op<=proof_end[l*112+104,1]<=dem<=jo and (m!='serial' or dem<=st)
                idx=list(reg).index(n);reuse=timeline[idx+1][0] if idx+1<len(timeline) else e
                assert rel<=reuse
                try:
                    _,_,stop=chain(events,jo,ed,launch,rel,z)
                    post_copy(events,stop,post,reuse);owned+=1
                except ValueError:miss.append(l)
                early+=int(st<dem);ready+=int(en<=dem)
                covered+=max(0,min(en,dem)-st);wait+=jo-dem;service+=en-st;disk+=de-ds
            rows.append(dict(row=row,started_early=early,ready=ready,owned=owned,miss=miss,
                             before_demand_ms=covered/1e6,join_ms=wait/1e6,service_ms=service/1e6,disk_ms=disk/1e6))
        arms[m]=dict(rows=rows,board=q['board'],host=q['host'],scope=q['scope'],h2d=sum(dma),
                     pins=dict(q['pins'],**{n:H(p/n) for n in ('cold.jsonl','temporal.jsonl','tickets.jsonl','loans.jsonl','gpu.tsv','addresses.jsonl')}))
    return dict(parent=ORACLE,faults=H(Path('faults.json')),arms=arms,
                qualifies=all(r['owned']==32 and r['started_early']==(0 if m=='serial' else 32)
                              for m,v in arms.items() for r in v['rows']))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    if sys.argv[1:]==['witness']:v=witness()
    elif sys.argv[1:]==['clock']:
        assert load(Path('witness.json'))['qualifies']
        with patch.object(panel,'B',ORACLE),patch.object(panel,'cell',cell):v=panel.clock()
    elif len(sys.argv)==3 and sys.argv[1]=='cell':
        name,b=sys.argv[2].split('.');cell(Path(sys.argv[2]),name,int(b));sys.exit(0)
    else:raise ValueError('unknown action')
    print(json.dumps(v,sort_keys=True,allow_nan=False))
