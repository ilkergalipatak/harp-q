"""Only fresh, qualified one-slot clocks, with original numerical and traffic checks."""
import argparse
import json
from pathlib import Path
from audit_mc1_physical_selector import MID,SCREEN,archive,bit_ids,ledger,physical,read,report,require
from audit_micro_wire import FIT,GPU,MANIFEST,MAP,verify_admission
from harpq.anchor_wire import encode_request,score_events
from harpq.down_generation import PACK,midpoint_files,verify_calls
from harpq.lazy_experts import bound_bytes
from harpq.mc1_selector_clock import schedule,summarize,times
from harpq.qsmall import verify_scope

SOURCE='01ddaab21e60961aab7620c0a6957a35fc15438ff92643d8cffb1f26f5393704'


def audit(clock,study,d,ext,confirm,lang,qual_pin,clock_pin):
    q=read(study/'verified.json',qual_pin)
    require(q['qualified'] and q==report(study,q['ledger'],d,ext,confirm,lang))
    bound_bytes(study/'clock-source.tgz',SOURCE,1<<20)
    midroot=d/'replicate-midpoint-v1';mid=read(midroot/'verified.json',MID)
    opins=ledger(midroot/'receipts.sha256',mid['ledger']);qpins=ledger(study/'receipts.sha256',q['ledger'])
    files=ledger(clock/'receipts.sha256',clock_pin)
    plan=read(ext/'slot-extents.json',SCREEN)['periods']
    require(set(files)=={tag+'/'+n+'.json' for tag,*_ in schedule() for n in ('result','stream','scope-start','scope-end')})
    prompts=midpoint_files(confirm/'panels/ids.npy',confirm/'second-source-score-v1/panels/ids.npy')
    used={read(study/path,h)['scope'] for path,h in qpins.items() if path.endswith('/scope-end.json')}
    last=max(read(study/path,h)['end'] for path,h in qpins.items() if path.endswith('/scope-end.json'))
    periods={}
    for tag,g,key,arm in schedule():
        folder=clock/tag;qt=f'g{g}-physical-{key}';pk=arm+'/'+qt
        reference=q['periods'][pk]
        r,w,a,b=[read(folder/(n+'.json'),files[tag+'/'+n+'.json']) for n in ('result','stream','scope-start','scope-end')]
        require(verify_scope(a,b,g,last,used)=='finished' and b['peak']<=g<<30 and b['events']['oom']==b['events']['oom_kill']==0)
        used.add(b['scope']);last=b['end'];verify_admission(GPU,r['idle'])
        require((r['gpu'],r['manifest'],r['map'],r['probe'],r['mc1']['pack'])==(GPU,MANIFEST,MAP,FIT,PACK))
        req=encode_request(prompts[key],4,'own')
        require(w['request']==req and w['rc']==0 and a['begin']<=w['launch']<w['events'][-1][1]<=b['end'])
        ev=score_events(w['launch'],w['events'],req,'own')
        require(w['scores']==ev and ev['tokens']==reference['tokens'] and ev['stop']==reference['stop'])
        x,c=archive(folder/'own.npz',r['panels']['own']['archive'],reference['positions'])
        require(bit_ids(x,c)==reference['bits'] and x[15:].argmax(1).tolist()==ev['tokens'] and
                verify_calls(r['mc1']['calls'],len(ev['tokens']))==reference['calls'])
        old=read(midroot/qt/'result.json',opins[qt+'/result.json'])
        phases=physical(r,old,b,g,arm,prompts[key]+ev['tokens'][:-1],ev['tokens'],x,c,plan[qt])
        for actual,expected in zip(phases,reference['phases'],strict=True):
            require(actual['forecast_match'] and all(actual[k]==expected[k] for k in
                    ('file_h2d','read_requests','completions','misses','hits')))
        pf=r['panels']['own']['prefill']['ns']
        require(type(pf) is int and pf>0 and type(r['init_ns']) is int and r['init_ns']>0)
        periods[tag]=dict(policy=arm,tokens=ev['tokens'],bits=reference['bits'],phases=phases,
            worker_prefill_ns=pf,worker_init_ns=r['init_ns'],host_peak=b['peak'],torch_reserved=r['peak_reserved'],
            **times(w['launch'],w['events'],req))
    return dict(qualification=qual_pin,clock_ledger=clock_pin,source=SOURCE,periods=periods,
                caps=summarize(periods),qualified_clocks=len(periods),unique_prompts=2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('clock','study','down','external','confirm','lang'):p.add_argument(k,type=Path)
    p.add_argument('qual');p.add_argument('pin');a=p.parse_args()
    print(json.dumps(audit(a.clock,a.study,a.down,a.external,a.confirm,a.lang,a.qual,a.pin),
                     sort_keys=True,allow_nan=False))
