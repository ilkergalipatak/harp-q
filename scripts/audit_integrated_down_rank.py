"""Compare the promoted flag with raw controls on three fixed same-input histories."""
import argparse,json
from pathlib import Path
from audit_fallback_decode_queue import read,arrays,verify_admission,GPU,admission_limits,check_bill,ranges
from harpq.rank_overlap_clock import tickets

SPECS=(('fit/decode-queue','b1/decode-queue','0fecdd7eee38c7654f12b6d3ea610939203d53b1d29126daec94683374a970c5',24),
       ('row-0/dev-ordinary','row-0/dev-ordinary','7b9516825f7a4a58d135e431c88c22638a70d944266928e3369a24d99bc1bbcd',64),
       ('row-32/dev-learned','row-32/dev-learned','8064e4456501753c30dc7854fc9815661d32f9249d7c209101ec220e1fb22add',64))

def audit(old,dev,root,pins):
    out={};scopes=set();last=0
    for j,((key,reference,dp,length),pin) in enumerate(zip(SPECS,pins,strict=True)):
        base=(dev if j else old)/reference;p=root/key
        r=read(p/'result.json',pin,8<<20);d=read(base/'result.json',dp,8<<20)
        verify_admission(GPU,r['idle'])
        if (any(r[z]!=d[z] for z in ('arm','boot','gpu','kernel','catalog','ring','table','table_h2d','shared_file',
                'shared_device','pool','slots','predictions','inputs')) or r['arm']!=key.split('/')[-1] or
            r['rank_schedule']!='same-input-before-base' or r['rank_pinned_bytes']!=896 or
            r['scope'] in scopes or not last<r['begin']<r['end'] or not 0<r['host_peak']<=2<<30 or
            not 0<r['peak']<=admission_limits(2)[2] or any(r['events'][k]!='0' for k in ('oom','oom_kill'))):
            raise ValueError('worker, placement or scope')
        scopes.add(r['scope']);last=r['end'];a=arrays(p,r);w=arrays(base,d)
        if a['logits'].shape!=(length,32000) or any(a[k].shape!=v.shape or a[k].dtype!=v.dtype or
                    a[k].tobytes()!=v.tobytes() for k,v in w.items()):raise ValueError('logits or ranks diverged')
        n=ready=completed=0;end=r['begin']
        for t,s,o in zip([0,*range(16,length)],r['steps'],d['steps'],strict=True):
            if (s['start']!=t or s['ns']<=0 or s['guest']<0 or len(s['base'])!=224 or any(
                    s.get(k)!=o.get(k) for k in ('count','kv','row','base','sources','up','down','groups','staging'))):
                raise ValueError('step or byte bill changed')
            if not t:
                if 'tickets' in s or 'bounds' in s:raise ValueError('unexpected early prefill')
                continue
            lo,hi=s['bounds']
            if not end<=lo<hi<=r['end'] or hi-lo!=s['ns']:raise ValueError('step bounds')
            end=hi;ready+=tickets(s['tickets'],lo,hi)[0];n+=32
            bills=s['native'] if j else [p[4] for p in s['phases']]
            if len(bills)!=32:raise ValueError('missing native layer')
            for i,bill in enumerate(bills):
                check_bill(bill,ranges(sorted(a['down'][t,i].tolist())),64);completed+=bill['cqes']
        out[key]=dict(logits=length*32000,tickets=n,ready=ready,completed_body_reads=completed,
                      reserved_peak=r['peak'],host_peak=r['host_peak'],control=dp,result=pin)
    return dict(histories=out,matched_logits=sum(v['logits'] for v in out.values()),
                checked_tickets=sum(v['tickets'] for v in out.values()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('old','dev','root'):p.add_argument(k,type=Path)
    p.add_argument('pins',nargs=3);a=p.parse_args()
    print(json.dumps(audit(a.old,a.dev,a.root,a.pins),sort_keys=True,allow_nan=False))
