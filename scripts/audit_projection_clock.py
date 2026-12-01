"""Replay the QF/FQ host decomposition against pinned, previously validated raw sessions."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_fallback_decode_queue import arrays,read,verify_admission,GPU,admission_limits,ranges,check_bill
from harpq.projection_clock import partition,contrast
from harpq.decode_queue import ORDERS

PRIOR='ebf662d34c8849e87ca7a7d7c7f7c2d344629687b5cf617fd5b940df17b5f83c'
PAIR=(('queue','full'),('full','queue'))

def audit(old,root,pins):
    previous=read(old/'verified.json',PRIOR);clock=0;scopes=set();blocks=[];ix=0;headroom=[]
    for b in previous['blocks']:
        q=b['queue'];gap=q['mean']-b['full']['mean'];host=sum(q['mean_phases_ms'][:4])
        headroom.append(dict(gap_ms=gap,host_sections_ms=host,remainder_ms=gap-host))
    for pair,order in enumerate(PAIR,1):
        block={}
        for arm in order:
            key='decode-'+arm;p=root/f'b{pair}'/key;ref=old/'b1'/key
            donor=read(ref/'result.json',previous['pins'][ORDERS[0].index(arm)],8<<20)
            r=read(p/'result.json',pins[ix],8<<20);ix+=1;verify_admission(GPU,r['idle'])
            if (r['arm']!=key or r['scope'] in scopes or not clock<r['begin']<r['end'] or
                any(r[k]!=donor[k] for k in ('boot','arm','ring','gpu','kernel','catalog','table','table_h2d',
                     'pool','slots','shared_file','shared_device','inputs','predictions')) or
                any(r['events'][k]!='0' for k in ('oom','oom_kill')) or not 0<r['host_peak']<=2<<30 or
                not 0<r['peak']<=admission_limits(2)[2]):raise ValueError('unmatched worker')
            scopes.add(r['scope']);clock=r['end'];a=arrays(p,r);want=arrays(ref,donor)
            if any(a[k].shape!=want[k].shape or a[k].dtype!=want[k].dtype or
                   a[k].tobytes()!=want[k].tobytes() for k in want):raise ValueError('outputs or actual bands changed')
            parts=[];wall=[];end=r['begin']
            for t,s,d in zip([0,*range(16,24)],r['steps'],donor['steps'],strict=True):
                if (s['start']!=t or s['guest']<0 or
                    any(s.get(k)!=d.get(k) for k in ('count','kv','row','base','sources','up','down','groups','staging'))):
                    raise ValueError('trace differs from qualified source and byte receipts')
                start,finish=s['host_bounds']
                if not end<=start<finish<=r['end']:raise ValueError('forward chronology')
                end=finish;names=[x[0] for x in s['base']]
                if len(names)!=224:raise ValueError('missing projections')
                # Cold admissions always come from disk, irrespective of where a matrix will live.
                vals=partition(s['projection_clock'],names,s['sources'],s['ns'],s['host_bounds'])
                if t and arm=='queue':
                    if len(s['phases'])!=32:raise ValueError('missing down layer')
                    for i,ph in enumerate(s['phases']):
                        if ph[0]!=i:raise ValueError('wrong layer')
                        check_bill(ph[4],ranges(sorted(a['down'][t,i].tolist())),64)
                if t>=18:parts.append(vals);wall.append(s['ns']/1e6)
            ms={k:sum(x[k] for x in parts)/6e6 for k in parts[0]}
            if abs(sum(ms.values())-np.mean(wall))>1e-8:raise ValueError('partition does not close')
            block[arm]=dict(parts_ms=ms,mean_ms=float(np.mean(wall)),p95_ms=float(np.percentile(wall,95)),
                tokens_ms=wall,host_peak=r['host_peak'],reserved_peak=r['peak'])
        blocks.append(block)
    if len(pins)!=4:raise ValueError('four independent workers required')
    return dict(previous=PRIOR,counterfactual=headroom,blocks=blocks,**contrast(blocks),pins=pins,
                matched_logit_scalars=4*24*32000)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('old',type=Path);p.add_argument('root',type=Path)
    p.add_argument('pins',nargs=4);a=p.parse_args();print(json.dumps(audit(a.old,a.root,a.pins),sort_keys=True,allow_nan=False))
