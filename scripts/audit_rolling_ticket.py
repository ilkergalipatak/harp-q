"""Verify the native proof/dependency timeline, full device wave and matched full-model clocks."""
import json
from bisect import bisect_left
import os
import sys
from pathlib import Path
from statistics import mean,median
from unittest.mock import patch
import audit_middle_proof as old
from audit_down_loan import cell as down,load,H,jsonl,compare_reads,device_totals,guarded_window
from wave_device import join_device

BASE='1bc0745b1900ef4ecd6e7f37777e371310332520890b8bd471df9c30318fac5a'
SCREEN='4c67908b7558c2b54a329de1288e49369dcda3f7b2cbb9cca4d4914fc10bb70c'


def cell(p,mode,b):
    v=down(p,'early',b);active=mode!='base'
    assert load(p/'wave-mode.json')==dict(mode=mode,layers=864 if active else 0,
                                          terminal=4032 if active else 0,allocator=['131072']*2,scope=v['scope'])
    v['pins']['wave']=H(p/'wave-mode.json');return v


def witness():
    tp=Path(os.environ['TP']);dl=Path(os.environ['DL'])
    assert H(dl/'report.json')==BASE and H(tp/'rolling.json')==SCREEN
    assert load(tp/'rolling.json')['qualifies'] and H(tp/'profile.json')==load(tp/'rolling.json')['profile']
    ref=tp/'profile';pins=load(tp/'profile.json')['pins']
    for n in ('gpu.tsv','addresses.jsonl'):assert H(ref/n)==pins[n]
    olda=jsonl(ref/'addresses.jsonl');unprofiled=load(dl/'report.json')['cells']['early.0']['data']
    def sizes(p,aa):
        with (p/'gpu.tsv').open() as f:return device_totals([guarded_window(x[5],10_000_000) for x in aa],f)
    original=sizes(ref,olda);arms={};scopes=set()
    for mode in ('serial','early'):
        p=Path('w.'+mode);q=cell(p,mode,0);assert q['scope'] not in scopes;scopes.add(q['scope'])
        a=jsonl(p/'addresses.jsonl');t=jsonl(p/'temporal.jsonl')[9:];kk=jsonl(p/'tickets.jsonl')[9:]
        assert len(a)==len(t)==len(kk)==18 and sizes(p,a)==original and sum(original)==52876541952
        with (p/'gpu.tsv').open() as f:gpu=[(int(x),int(y),int(n),k) for x,y,n,k in (line.split() for line in f)]
        worker=load(p/'worker.json');before=ready=overlaps=late_fences=0;rows=[];pairs=0
        for i,(rec,tr,(epoch,gr)) in enumerate(zip(a,t,kk,strict=True)):
            row,j,s,e,direct,_=rec;assert rec[:2]==olda[i][:2]==[40+i//9,i%9] and epoch==i+9
            compare_reads(olda[i][4],direct,[],[]);step=worker['rows'][1+i//9]['steps'][j]
            assert step['ns']==e-s and step['guest']==sum(z for _,_,z in direct)
            assert original[i]==step['projection_h2d'][0]+step['gates'][0]
            hit=4<=j<=6;events=[v for v in gpu if s<=v[0]<e]
            dev=join_device(events,hit);assert all(y<=e for _,y in dev.values())
            # The pinned CUPTI shim labels non-H2D memcpy "other_copy".
            reads=sorted((x,y) for x,y,n,k in events if k=='other_copy' and n==32)
            checks={(r,k):(x,y) for tag,r,k,x,y in tr if tag=='verify'}
            assert len(checks)==sum(tag=='verify' for tag,*_ in tr)==(896 if hit else 1120)
            assert [v['row'] for v in gr]==([] if hit else [r for r in range(0,3584,8) if not (r//112)%2])
            assert [(v['off'],v['size']) for v in gr]==[(off,z) for k,off,z in direct if k=='tail']
            duration=disk=auth=joint=wait=0;previous=0
            for v in gr:
                r=v['row'];assert v['epoch']==epoch and v['fill']==(j==3) and (v['off'],v['size'])==(r*122880,983040)
                op,st,rd,ck,de,jo,up,rel,em=[v[k] for k in ('opened','start','disk_end','checked','demand','joined','uploaded','released','emitted')]
                a0,a1=checks[r,0];b0,b1=checks[r,1];c0,c1=checks[r,2]
                assert s<=a0<a1<=b0<b1<=op<=st<rd<=c0<c1<=ck<=jo<=up<=rel<=em<=e
                assert previous<=op and op<=de<=jo and (mode!='serial' or de<=st)
                # Physical positive device transfer, checked CPU body and confirmed upload
                # before slot release; the corresponding expand is after the H2D on GPU.
                ds,df=dev[r,2];assert jo<=ds<df<=rel and df<=dev[r,3][0]
                idx=bisect_left(reads,(df,));edges=reads[idx:idx+2];assert len(edges)==2
                (s0,e0),(s1,e1)=edges
                assert df<=s0<e0<=s1<e1<=dev[r,3][0] and jo<=v['fenced']<up
                late_fences+=df>v['fenced']
                previous=em;before+=st<de;ready+=ck<=de
                duration+=ck-st;disk+=rd-st;auth+=c1-c0;wait+=jo-de
                if r%112<104:
                    b=checks[r+8,0];m=checks[r+8,1]
                    assert op<=b[0]<b[1]<=m[0]<m[1]<=de
                    both=sum(max(0,min(ck,y)-max(st,x)) for x,y in (b,m))
                    joint+=both;overlaps+=both>0;pairs+=1
            rows.append([row,j,*[n/1e6 for n in (duration,disk,auth,joint,wait)]])
        assert pairs==2496 and (before==ready==overlaps==0 if mode=='serial' else before>0 and overlaps>0)
        d=[r[1] for r in q['data'].values()]
        pct=100*(median(x for z in d for x in z)/median(x for _,z in unprofiled.values() for x in z)-1)
        active=[r[2:] for r in rows if r[1] in (1,2,3,7,8)]
        arms[mode]=dict(pairs=pairs,tickets=2688,diagnostic_d2h=64*2688,late_normal_fences=late_fences,
            started_early=before,ready=ready,overlapping_pairs=overlaps,
            h2d=sum(original),scope=q['scope'],board=q['board'],host=q['host'],reserved=q['reserved'],pct=pct,
            miss_ms=dict(zip(('service','disk','proof','with_next_parent_proof','wait'),map(mean,zip(*active)),strict=True)),
            pins=dict(q['pins'],**{n:H(p/n) for n in ('tickets.jsonl','temporal.jsonl','addresses.jsonl','gpu.tsv')}))
    return dict(parent=BASE,screen=SCREEN,arms=arms)


def clock():
    with patch.object(old,'cell',cell),patch.object(old,'B',BASE):return old.clock()


if __name__=='__main__':
    if not __debug__:raise RuntimeError('research checks require assertions')
    print(json.dumps({'witness':witness,'clock':clock}[sys.argv[1]](),sort_keys=True,allow_nan=False))
