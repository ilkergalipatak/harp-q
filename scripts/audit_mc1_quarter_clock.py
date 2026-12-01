"""Check each fresh clock against its own previously admitted bit and I/O evidence."""
import argparse
import json
from pathlib import Path
from audit_mc1_physical_selector import (archive,bit_ids,encode_request,ledger,physical,read,
    require,score_events,verify_admission,verify_calls,verify_scope)
from audit_mc1_quarter import MID,NAMES,audit as qualify
from audit_micro_wire import FIT,GPU,MANIFEST,MAP
from harpq.down_generation import PACK
from harpq.lazy_experts import bound_bytes
from harpq.mc1_quarter import files,expected_traffic
from harpq.mc1_quarter_clock import schedule,summarize
from harpq.mc1_selector_clock import times


def audit(clock,qual,midroot,confirm,lang,qpin,cpin,source):
    q=read(qual/'verified.json',qpin)
    require(q['eligible_pairs'] and q==qualify(qual,midroot,confirm,lang,q['ledger']))
    bound_bytes(clock/'clock-source.tgz',source,1<<20)
    jobs=schedule(q['eligible_pairs']);rows=[v.split() for v in bound_bytes(clock/'receipts.sha256',cpin,64<<10).decode().splitlines()]
    pins={name:v for v,name in rows}
    require(len(pins)==len(rows) and set(pins)=={'clock-source.tgz'}|{t+'/'+n+'.json' for t,*_ in jobs for n in NAMES}
            and pins['clock-source.tgz']==source)
    mid=read(midroot/'verified.json',MID);oldpins=ledger(midroot/'receipts.sha256',mid['ledger'])
    qrows=[v.split() for v in bound_bytes(qual/'receipts.sha256',q['ledger'],64<<10).decode().splitlines()]
    last=max(read(qual/path,h)['end'] for h,path in qrows if path.endswith('/scope-end.json'))
    used={v['scope'] for v in q['periods'].values()};periods={}
    prompts=files(confirm/'panels/ids.npy',confirm/'second-source-score-v1/panels/ids.npy')
    for tag,g,key,row,arm in jobs:
        folder=clock/tag
        ref=q['periods'][f'g{g}-q{row:03}-{arm}-physical-{key}']
        r,w,a,b=[read(folder/(n+'.json'),pins[tag+'/'+n+'.json']) for n in NAMES]
        require(verify_scope(a,b,g,last,used)=='finished' and b['peak']<=g<<30)
        used.add(b['scope']);last=b['end'];verify_admission(GPU,r['idle'])
        require((r['gpu'],r['manifest'],r['map'],r['probe'],r['mc1']['pack'])==(GPU,MANIFEST,MAP,FIT,PACK))
        prompt=prompts[key,row];req=encode_request(prompt,4,'own')
        require(w['request']==req and w['rc']==0 and a['begin']<=w['launch']<w['events'][-1][1]<=b['end'])
        ev=score_events(w['launch'],w['events'],req,'own');tok=ev['tokens']
        require(ev==w['scores'] and tok==ref['tokens'] and ev['stop']==ref['stop'])
        p=r['panels']['own'];x,c=archive(folder/'own.npz',p['archive'],15+len(tok))
        require(bit_ids(x,c)==ref['bits'] and x[15:].argmax(1).tolist()==tok and
                verify_calls(r['mc1']['calls'],len(tok))==ref['calls'])
        oldtag=f'g{g}-physical-{key}';baseline=mid['periods'][oldtag]
        price=expected_traffic(c,[baseline['prefill_file_h2d'],*baseline['warm_file_h2d'][:len(tok)-1]])
        phases=physical(r,read(midroot/oldtag/'result.json',oldpins[oldtag+'/result.json']),b,g,arm,
                        prompt+tok[:-1],tok,x,c,{'one_slot':{arm.split('-')[0]:price}})
        for live,refphase in zip(phases,ref['phases'],strict=True):
            require(live['forecast_match'] and all(live[k]==refphase[k] for k in
                    ('file_h2d','hits','misses','read_requests','completions')))
        require(type(r['init_ns']) is int and r['init_ns']>0 and type(p['prefill']['ns']) is int and p['prefill']['ns']>0)
        periods[tag]=dict(policy=arm,tokens=tok,stop=ev['stop'],bits=ref['bits'],phases=phases,
            host_peak=b['peak'],torch_reserved=r['peak_reserved'],worker_init_ns=r['init_ns'],
            worker_prefill_ns=p['prefill']['ns'],**times(w['launch'],w['events'],req))
    return dict(qualification=qpin,clock_ledger=cpin,source=source,periods=periods,
                eligible_pairs=q['eligible_pairs'],cap_source=summarize(q['eligible_pairs'],periods))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('clock','qual','midroot','confirm','lang'):p.add_argument(k,type=Path)
    for k in ('qpin','cpin','source'):p.add_argument(k)
    a=p.parse_args();print(json.dumps(audit(**vars(a)),sort_keys=True,allow_nan=False))
