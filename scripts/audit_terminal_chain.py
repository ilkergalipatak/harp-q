"""Verify per-row physical provenance, then quantify inclusive and non-overlapping intervals."""
import json
import os
from pathlib import Path
from statistics import mean, median
from audit_down_loan import H, cell, compare_reads, device_totals, guarded_window, jsonl, load
from stream_spans import _union, without_device
from terminal_chain import align, TAIL

BASELINE='1bc0745b1900ef4ecd6e7f37777e371310332520890b8bd471df9c30318fac5a'
WITNESS='54e5f7b1a3850b295ce9ba455ffc6b7ef8743f88add0a29df1faf844cd55059e'
STRATA='606bb6e49bb27fb66ace5875ab47bd1f15a5aa15bc16c416dc4f28fa142b45a5'


def audit(root,parent):
    p=root/'profile';q=cell(p,'early',0);ref=parent/'w.early'
    assert H(parent/'report.json')==BASELINE and H(parent/'witness.json')==WITNESS and H(parent/'tail-states.json')==STRATA
    wp=load(parent/'witness.json')['arms']['early']['pins']
    for n in ('addresses.jsonl','gpu.tsv'):assert H(ref/n)==wp[n]
    addr=jsonl(p/'addresses.jsonl');old=jsonl(ref/'addresses.jsonl')
    def physical(directory,a):
        with (directory/'gpu.tsv').open() as f:return device_totals([guarded_window(x[5],10_000_000) for x in a],f)
    actual=physical(p,addr);assert actual==physical(ref,old) and sum(actual)==52876541952
    with (p/'gpu.tsv').open() as f:gpu=[(int(s),int(e),int(n),k) for s,e,n,k in (l.split() for l in f)]
    log=jsonl(p/'terminal.jsonl');trace=jsonl(p/'temporal.jsonl')[9:];loans=jsonl(p/'loans.jsonl')[9:]
    proof=load(p/'readback.json')
    assert len(proof)==216 and [x[:2] for x in proof]==[[j,l] for j in range(27) if j%9 for l in range(23,32)]
    evidence={(j,l):(n,normal,checked) for j,l,n,normal,checked in proof}
    late_normal=readback_bytes=0
    assert len(addr)==len(old)==len(trace)==len(loans)==18 and [r[0] for r in log]==[40,41]
    worker=load(p/'worker.json');groups={};steps=[];window_count=0
    for i,(record,prior,tr,loan) in enumerate(zip(addr,old,trace,loans,strict=True)):
        row,j,start,stop,reads,guard=record;assert [row,j]==prior[:2]==[40+i//9,i%9]
        compare_reads(prior[4],reads,[],[])
        s=worker['rows'][1+i//9]['steps'][j]
        assert s['ns']==stop-start and s['guest']==sum(n for _,_,n in reads)
        assert s['projection_h2d'][0]+s['gates'][0]==actual[i]
        events=[v for v in gpu if start<=v[0]<stop];device=[(a,b) for a,b,_,_ in events]
        assert all(a<b<=stop for a,b in device)
        switches=log[i//9][1];assert [x[:3] for x in switches]==[[3,0,210<<20],[7,210<<20,0]]
        switch=[(a,b) for step,_,_,a,b in switches if j==step]
        assert all(start<=a<b<=stop for a,b in switch)
        records=log[i//9][2];assert len(records)==4032
        selected=records[448*j:448*(j+1)]
        assert [v['row'] for v in selected]==list(range(0,3584,8))
        states=[v['state'] for v in selected];expected='fill' if j==3 else 'hit' if 4<=j<=6 else 'stream'
        assert states==['absent' if (r//14)%2 else expected for r in range(448)]
        chain=align(events,states)
        checks={(row,k):(a,b) for tag,row,k,a,b in tr if tag=='verify'}
        assert len(checks)==sum(tag=='verify' for tag,*_ in tr)==(896 if expected=='hit' else 1120)
        tail_addrs=[(o,n) for k,o,n in reads if k=='tail'];identity=[]
        spans={k:[] for k in ('disk','proof','copy','h2d','expand','parent_proof','switch')};spans['switch']=switch
        ceiling=0;previous=start
        for rec,(dma,kernel) in zip(selected,chain,strict=True):
            r=rec['row'];launch,returned=rec['launch']
            assert previous<=launch<=returned<=stop and checks[r,0][1]<=checks[r,1][0]<checks[r,1][1]<=launch
            previous=returned
            if rec['state']=='absent':assert dma is None and (r,2) not in checks;continue
            spans['parent_proof'].extend((checks[r,0],checks[r,1]));spans['expand'].append(kernel)
            if expected=='hit':
                assert dma is None and (r,2) not in checks and 'disk' not in rec and 'host_copy' not in rec
                continue
            a,b,off,n=rec['disk'];u,v=checks[r,2];x,y=rec['host_copy'];h0,h1=dma
            assert n==TAIL and off==r*122880 and checks[r,1][1]<=a<b<=u<v<=x<y<=launch
            assert y<=h0<h1<=kernel[0]
            identity.append((off,n))
            for key,span in zip(('disk','proof','copy','h2d'),((a,b),(u,v),(x,y),dma),strict=True):spans[key].append(span)
            # Fixed trace: only time between the already verified parent and
            # the original read demand can hide an earlier check/read there.
            ceiling+=min(a-checks[r,1][1],(b-a)+(v-u));window_count+=1
        assert identity==tail_addrs and len(identity)==(0 if expected=='hit' else 224)
        assert sum(n for _,n in identity)==(0 if expected=='hit' else 210<<20)
        epoch,ls=loan;assert epoch==9+i and len(ls)==(9 if j else 0)
        d2h=sorted((x,y) for x,y,n,k in events if k=='other_copy' and n==32)
        assert len(d2h)==2*len(ls)
        for z,entry in enumerate(ls):
            l=23+z
            assert entry['key'][:2]==[epoch,l]
            a,b=entry['joined'],entry['uploaded']
            copies=[(x,y,n) for x,y,n,k in events if k=='h2d' and a<y and x<b]
            assert copies and all(a<=x<y<=b for x,y,_ in copies) and sum(n for _,_,n in copies)==entry['key'][4]
            n,normal,checked=evidence[epoch,l]
            assert n==entry['key'][4] and entry['framework_return']<=normal<checked<=b<=entry['released']
            end=max(y for x,y,n in copies);late_normal+=int(end>normal)
            (x1,y1),(x2,y2)=d2h[2*z:2*z+2]
            following=min((x for x,y,n,k in events if k=='h2d' and x>=end),default=stop)
            assert end<=x1<y1<=x2<y2<=following
            readback_bytes+=64
        cpu=spans['disk']+spans['proof']+spans['copy']
        cpu_ns=_union(cpu);assert cpu_ns==sum(_union(spans[k]) for k in ('disk','proof','copy'))
        point={k:_union(v)/1e6 for k,v in spans.items()}
        point.update(cpu_without_device=without_device(cpu,device)/1e6,terminal_service_union=_union(cpu+spans['h2d'])/1e6,
                     current_parent_window=ceiling/1e6,forward=s['ns']/1e6)
        label='prefill' if not j else 'fill' if j==3 else 'release' if j==7 else 'hit' if expected=='hit' else 'ordinary'
        groups.setdefault(label,[]).append(point);steps.append([row,j,label,point])
    assert {k:len(v) for k,v in groups.items()}==dict(prefill=2,ordinary=6,fill=2,hit=6,release=2)
    baseline=load(parent/'report.json')['cells']['early.0']['data'];assert q['scope']!=load(parent/'report.json')['cells']['early.0']['scope']
    pct=100*(median(x[3]['forward'] for x in steps if x[1])/median(v for _,d in baseline.values() for v in d)-1)
    return dict(parent=BASELINE,witness=WITNESS,strata=STRATA,source=H(root/'execution.sha256'),board=q['board'],
                host=q['host'],reserved=q['reserved'],scope=q['scope'],h2d=sum(actual),terminal_reads=window_count,
                perturb_pct=pct,qualified=abs(pct)<=10,old_fence_late=late_normal,diagnostic_d2h_B=readback_bytes,
                means={k:{n:mean(row[n] for row in v) for n in v[0]} for k,v in groups.items()},
                steps=steps,pins=dict(q['pins'],**{n:H(p/n) for n in ('addresses.jsonl','loans.jsonl','temporal.jsonl','terminal.jsonl','gpu.tsv','readback.json')}))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence requires assertions')
    print(json.dumps(audit(Path.cwd(),Path(os.environ['DL'])),sort_keys=True,allow_nan=False))
