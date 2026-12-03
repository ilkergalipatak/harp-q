"""Check original physical addresses, device bytes, proof-to-consumer order and clocks."""
import json
import os
import sys
from bisect import bisect_right
from pathlib import Path
import numpy as np
from audit_group_lookahead import cell as original,jsonl,load,H,compare,guarded_window,compare_reads,device_totals
from stream_spans import _union,without_device

B='d758f93d87aa133e2ab3d76847a2d3ed3ad6e17d6a98822adf23e04f1c0dc357'
W='a24a6448d59ebd3fe8ef4e6fc4520807ca9c892628c804a7d3ce977ea4167dac'


def cell(p,mode,b):
    v=original(p,'ahead',b)
    assert load(p/'mode.json')==dict(mode=mode,epochs=0 if mode=='base' else 27,
               proofs=0 if mode=='base' else 27*448,scope=v['scope'])
    v['pins']['mode']=H(p/'mode.json')
    return v


def witness():
    la=Path(os.environ['LA']);assert H(la/'report.json')==B and H(la/'witness.json')==W
    pins=load(la/'witness.json')['arms']['ahead']['pins'];parent=la/'w.ahead'
    for n,k in [('addresses.jsonl','addresses'),('gpu.tsv','gpu')]:assert H(parent/n)==pins[k]
    prev=jsonl(parent/'addresses.jsonl')
    with (parent/'gpu.tsv').open() as f:refcopies=device_totals([guarded_window(v[5],10_000_000) for v in prev],f)
    arms={};scopes=set()
    for mode in ('serial','early'):
        p=Path('w.'+mode);v=cell(p,mode,0);assert v['scope'] not in scopes;scopes.add(v['scope'])
        a=jsonl(p/'addresses.jsonl');tr=jsonl(p/'temporal.jsonl');loans=jsonl(p/'middle.jsonl')
        assert len(a)==18 and len(tr)==len(loans)==27
        windows=[guarded_window(e[5],10_000_000) for e in a];starts=[s for s,_ in windows];gpu=[[] for _ in a]
        with (p/'gpu.tsv').open() as f:copies=device_totals(windows,f)
        with (p/'gpu.tsv').open() as f:
            for line in f:
                s,e,*_=line.split('\t');s,e=int(s),int(e);i=bisect_right(starts,s)-1
                if i>=0 and s<windows[i][1]:gpu[i].append((s,e))
        assert copies==refcopies and sum(copies)==52876541952
        work=load(p/'worker.json');decode=[];started=0
        for i,(record,old,ev,tokens,n) in enumerate(zip(a,prev,tr[9:],loans[9:],copies,strict=True)):
            row,j,s,e,reads,guards=record;assert [row,j]==old[:2]==[40+i//9,i%9]
            step=work['rows'][1+i//9]['steps'][j];assert guards[2:4]==[s,e] and e-s==step['ns']
            compare_reads(old[4],reads,[],[])
            assert sum(q[2] for q in reads)==step['guest'] and n==step['gates'][0]+step['projection_h2d'][0]
            assert all(s<=x<y<=e for tag,r,k,x,y in ev)
            rs=[(r,k,x,y) for tag,r,k,x,y in ev if tag=='read']
            proofs={(r,k):(x,y) for tag,r,k,x,y in ev if tag=='verify'}
            assert len(tokens)==len(rs)==448 and len(ev)-448==len(proofs)==(896 if j in (4,5,6) else 1120)
            mids=[];covered=wait=0;before=0
            for m,(t,(r,k,x,y)) in enumerate(zip(tokens,rs,strict=True)):
                assert (r,k)==(8*m,m%2) and t[:5]==[9+i,r,k,(9+i)*448+m,1]
                opened,demand,admitted,owned=t[5:];b0,b1=proofs[r,0];m0,m1=proofs[r,1]
                assert s<=y<=b0<b1<=opened<=demand<=admitted<=owned<=e
                assert opened<=m0<m1<=admitted
                if m:assert tokens[m-1][-1]<=b0
                if m>=2:assert tokens[m-2][-1]<=x
                if m and not m%14:assert tokens[m-1][-1]<=x
                if mode=='serial':assert demand<=m0
                mids.append((m0,m1));covered+=max(0,min(m1,demand)-m0)
                wait+=admitted-demand;before+=int(m0<demand)
            if j:
                decode.append([_union(mids),covered,wait,_union(mids)-without_device(mids,gpu[i])]);started+=before
        assert len(decode)==16 and (started==0 if mode=='serial' else started>0)
        arms[mode]=dict(h2d=sum(copies),started_before_demand=started,groups=7168,
            mean_ms=dict(zip(('middle','before_demand','join','with_device'),(np.mean(decode,axis=0)/1e6).tolist())),
            board=v['board'],host=v['host']['peak'],scope=v['scope'],
            pins=dict(v['pins'],**{n:H(p/n) for n in ('addresses.jsonl','temporal.jsonl','middle.jsonl','gpu.tsv')}))
    return dict(parent=B,prior_witness=W,arms=arms)


def clock():
    cells={};scopes=set();rows={};metrics={}
    for mode in ('base','serial','early'):
        rows[mode]={};group=[]
        for b in range(4):
            p=Path(f'{mode}.{b}');v=cell(p,mode,b);assert v['scope'] not in scopes
            scopes.add(v['scope']);group.append(v);cells[str(p)]=v;rows[mode].update(v['data'])
        times=list(rows[mode].values());steps=[x for _,a in times for x in a]
        metrics[mode]=dict(request_s=float(np.median([s for s,_ in times])),decode_ms=np.quantile(steps,[.5,.95]).tolist(),
                    mean_ms=float(np.mean(steps)),board=max(v['board'] for v in group),host=max(v['host']['peak'] for v in group))
    return dict(parent=B,witness=H(Path('witness.json')),faults=H(Path('faults.json')),metrics=metrics,cells=cells,
                comparisons={n:compare(rows['early'],rows[n],True) for n in ('base','serial')})


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence requires assertions')
    v={'witness':witness,'clock':clock}[sys.argv[1]]()
    print(json.dumps(v,sort_keys=True,allow_nan=False))
