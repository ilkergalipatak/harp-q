"""Audit an isolated rank-handoff prototype; Q and F use the unchanged serving worker."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_projection_clock import PRIOR
from audit_fallback_decode_queue import arrays,read,verify_admission,GPU,admission_limits,ranges,check_bill,WARM
from harpq.rank_overlap_clock import tickets,decision,ORDER
from harpq.decode_queue import ORDERS

def audit(old,root,pins):
    prev=read(old/'verified.json',PRIOR);donors={};clock=0;scopes=set();blocks=[];ix=0
    for k in ('queue','full'):
        ref=old/'b1'/('decode-'+k);donor=read(ref/'result.json',prev['pins'][ORDERS[0].index(k)],8<<20)
        donors[k]=donor,arrays(ref,donor)
    for b,order in enumerate(ORDER,1):
        block={}
        for arm in order:
            early=arm=='early';k='queue' if early else arm;tag='decode-'+k
            d,want=donors[k];p=root/f'b{b}'/arm/tag;r=read(p/'result.json',pins[ix],8<<20);ix+=1
            verify_admission(GPU,r['idle'])
            if (r['arm']!=tag or r['scope'] in scopes or not clock<r['begin']<r['end'] or
                any(r[z]!=d[z] for z in ('boot','gpu','ring','kernel','catalog','table','table_h2d','pool','slots',
                         'shared_file','shared_device','inputs','predictions')) or
                (r.get('rank_schedule'),r.get('rank_pinned_bytes'))!=(('same-input-before-base',896) if early else (None,None)) or
                not 0<r['host_peak']<=2<<30 or not 0<r['peak']<=admission_limits(2)[2] or
                any(r['events'][z]!='0' for z in ('oom','oom_kill'))):raise ValueError('admission, placement or budget')
            clock=r['end'];scopes.add(r['scope']);a=arrays(p,r)
            if any(a[z].shape!=v.shape or a[z].dtype!=v.dtype or a[z].tobytes()!=v.tobytes()
                   for z,v in want.items()):raise ValueError('score or route drift')
            wall=[];logs=[];pos_end=r['begin'];ranges_seen=0
            for t,s,orig in zip([0,*range(16,24)],r['steps'],d['steps'],strict=True):
                if (any(s.get(z)!=orig.get(z) for z in ('start','count','kv','row','base','sources','up','down','groups','staging')) or
                    s['ns']<=0 or s['guest']<0 or s['start']!=t or len(s['base'])!=224 or 'projection_clock' in s):
                    raise ValueError('changed step, file/H2D bill or instrumentation')
                if t and k=='queue':
                    if len(s['phases'])!=32:raise ValueError('missing down receipts')
                    for i,ph in enumerate(s['phases']):
                        if ph[0]!=i:raise ValueError('wrong layer')
                        spans=ranges(sorted(a['down'][t,i].tolist()));check_bill(ph[4],spans,64)
                        if t>=18:ranges_seen+=len(spans)
                if early and t:
                    begin,end=s['bounds']
                    if end-begin!=s['ns'] or not pos_end<=begin<=end<=r['end']:raise ValueError('step chronology')
                    pos_end=end;z=tickets(s['tickets'],begin,end)
                    if t>=18:logs.append(z)
                elif 'tickets' in s or 'bounds' in s:raise ValueError('unexpected rank ticket')
                if t>=18:wall.append(s['ns']/1e6)
            block[arm]=dict(mean=float(np.mean(wall)),p95=float(np.percentile(wall,95)),tokens_ms=wall,
                host_peak=r['host_peak'],reserved_peak=r['peak'],body_ranges=ranges_seen,
                warm_file_h2d=WARM['full' if k=='full' else 'learned'],
                ready=sum(v[0] for v in logs),tickets=32*len(logs),base_window_ms=sum(v[1] for v in logs)/6e6,
                join_ms=sum(v[2] for v in logs)/6e6)
        blocks.append(block)
    if len(pins)!=9:raise ValueError('nine pins required')
    return dict(blocks=blocks,**decision(blocks),matched_logits=9*24*32000,pins=pins,prior=PRIOR)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('old',type=Path);p.add_argument('root',type=Path)
    p.add_argument('pins',nargs=9);a=p.parse_args();print(json.dumps(audit(a.old,a.root,a.pins),sort_keys=True,allow_nan=False))
