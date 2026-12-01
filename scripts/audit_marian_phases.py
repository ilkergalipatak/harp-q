"""Compare both directions with the authenticated ordinary worker and its source tiers."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_marian_bands import GPU,read,require
from audit_marian_clock import check_entry,ledger,parts,unique_periods
from audit_marian_policy_clock import EVIDENCE
from harpq.integrity import sha256_file
from harpq.marian_phase import account,phase_view,target,PHASES,NESTED
from harpq.marian_fetch import continuation_misses,sentence_cost,nominate,REGIONS
from harpq.mixtral_wsl import verify_admission


def period(folder,m,ref,records,i,split=False):
    warm,want,fenced=phase_view(records,i)
    same=('arm','panel','view','core','cal','teacher','streamed','gpu','torch','cache','retained_gpu_host_bytes')
    require(all(m[k]==ref[k] for k in same) and m['phase_period']==i and m['fenced'] is fenced
            and m.get('split_fetch',False) is split
            and m['clock_period'] is None and all(k not in m for k in ('static_control','policy_period'))
            and m['retained_gpu_host_bytes']==[393216,786432] and m['cache']=='wide','changed physical worker')
    events=dict(l.split() for l in m['events'].splitlines())
    require(0<m['peak']<=m['host_cap']==4<<30 and m['swap']==0 and m['torch_peak']>0 and
            events['oom']==events['oom_kill']=='0','host envelope')
    lo,hi=m['clock_window'];prev=lo
    require(len(m['parts'])==1 and len(m['warmups'])==2,'missing process outputs')
    rows=read(folder/'part-016.json',m['parts'][0])
    require(len(rows)==16,'truncated scored cohort')
    clocks=[];outer=[0]*5;inner=[0]*3;bill=[0,0]
    split_ns=[0]*3;misses=0
    for j,(old,new) in enumerate(zip(warm+want,m['warmups']+rows,strict=True)):
        require(('phase' in new)==fenced,'unexpected diagnostic record')
        require(('fetch_records' in new)==(split and fenced),'unexpected file-time witness')
        _,_,ns=check_entry(old,{k:v for k,v in new.items() if k not in ('phase','fetch_records')},prev,hi)
        prev=new['clock']['end'];tiers=bytes.fromhex(old['sources'])
        require(len(tiers)==6*len(new['ids']),'wrong source count')
        if j>=2:
            clocks.extend(ns)
            bill=[x+y for x,y in zip(bill,old['file_h2d'],strict=True)]
            if split:misses+=continuation_misses(tiers)
        if fenced:
            if split:
                n,split_costs=sentence_cost(tiers,bytes.fromhex(old['bands']),new['phase'],new['fetch_records'])
                require(n==continuation_misses(tiers),'missing measured file call')
                if j>=2:
                    split_ns=[a+b for a,b in zip(split_ns,split_costs)]
            for pos,(call,samples) in enumerate(zip(new['clock']['calls'],new['phase'],strict=True)):
                v,w=account(call,tiers[6*pos:6*pos+6],samples)
                if j>=2 and pos>0:
                    outer=[a+b for a,b in zip(outer,v)]
                    inner=[a+b for a,b in zip(inner,w)]
    extra={}
    if split:
        require(sum(split_ns)==inner[0],'incomplete physical fetch partition')
        extra=dict(fetch_ns=split_ns,continuation_file_misses=misses)
    return (m['group'],lo,hi),dict(fenced=fenced,reverse=i>=2,n=len(clocks),**extra,
            decode_ns=sum(clocks),mean_ms=float(np.mean(clocks)/1e6),p95_ms=float(np.quantile(clocks,.95)/1e6),
            fc2_ns=outer,nested_ns=inner,whole_sentence_file_h2d=bill,
            host_peak=m['peak'],torch_peak=m['torch_peak'])


def report(study,d,pin,split=False):
    src=study/'cache-v1/wide/teacher-stream'
    key='wide/teacher-stream/manifest.json'
    ref=read(src/'manifest.json',ledger(EVIDENCE/'marian-cache.sha256')[key]);records=list(parts(src,ref))
    require(sha256_file(d/'receipts.sha256')==pin,'unsealed phase ledger')
    seals=ledger(d/'receipts.sha256')
    require(set(seals)=={p for i in range(4) for p in (f'idle-{i}.json',f'p{i}/manifest.json')},'incomplete ledger')
    scopes=[];cells=[]
    for i in range(4):
        name=f'idle-{i}.json';verify_admission(GPU,read(d/name,seals[name]))
        folder=d/f'p{i}';key=f'p{i}/manifest.json'
        s,v=period(folder,read(d/key,seals[key]),ref,records,i,split)
        scopes.append(s);cells.append(v)
    unique_periods(scopes)
    require(all(v['n']==cells[0]['n'] and v['whole_sentence_file_h2d']==cells[0]['whole_sentence_file_h2d']
                for v in cells),'unequal panel or physical reads')
    sums=[cells[i]['fc2_ns'] for i in (1,2)]
    f=[cells[i]['decode_ns'] for i in (1,2)];c=[cells[i]['decode_ns'] for i in (0,3)]
    leader,whole=target(sums,f,c)
    ratios=[a/b for a,b in zip(f,c)]
    extra={}
    if split:
        require(all(v['continuation_file_misses']==cells[0]['continuation_file_misses']>0 for v in cells),
                'unmatched misses')
        times=[cells[i]['fetch_ns'] for i in (1,2)]
        extra=dict(fetch_regions=REGIONS,fetch_target=nominate(times,ratios),
                   fetch_shares=[[t/sum(row) for t in row] for row in times],
                   decoder_shares=[[t/total for t in row] for row,total in zip(times,f)])
    return dict(ledger=pin,periods=cells,regions=PHASES,nested=NESTED,fc2_leader=leader,**extra,
                whole_clock_guard=whole,fenced_to_ordinary=[a/b for a,b in zip(f,c)],
                fc2_share=[sum(r)/a for r,a in zip(sums,f)],shares=[[x/sum(r) for x in r] for r in sums],
                external_latency=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('out',type=Path)
    p.add_argument('pin');p.add_argument('--split-fetch',action='store_true')
    a=p.parse_args();print(json.dumps(report(a.study,a.out,a.pin,a.split_fetch),sort_keys=True,allow_nan=False))
