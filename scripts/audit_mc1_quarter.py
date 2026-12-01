"""Independently check all eight prompts before admitting any clocks."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_mc1_physical_selector import (MID,archive,aligned,bit_ids,compare_outputs,encode_request,
    ledger,physical,read,require,score_events,trajectory_pass,verify_admission,verify_calls,verify_scope)
from audit_micro_wire import FIT,GPU,MANIFEST,MAP
from harpq.down_generation import PACK
from harpq.fixed_band_evidence import ranks_from_votes
from harpq.lazy_experts import bound_bytes
from harpq.mc1_quarter import cases,eligible,expected_traffic,files
from harpq.qlayer import micro_pages

WORKER='b9a30c44a7a97c1c926bd527d301a3141055708ea0e393a89661a75fae1e7825'
NAMES=('result','stream','scope-start','scope-end')


def audit(root,midroot,confirm,lang,pin,*,through=None):
    roster=cases()
    if through is not None:
        if not 1<=through<len(roster):raise ValueError('partial progress is never clock admission')
        roster=roster[:through]
    rows=[line.split() for line in bound_bytes(root/'receipts.sha256',pin,64<<10).decode().splitlines()]
    pins={name:h for h,name in rows}
    require(len(pins)==len(rows) and set(pins)=={'worker.tgz'}|{f'{t}/{n}.json' for t,*_ in roster for n in NAMES}
            and pins['worker.tgz']==WORKER)
    bound_bytes(root/'worker.tgz',WORKER,1<<20)
    mid=read(midroot/'verified.json',MID);require(mid['vs_issued_passed'] and mid['pack']==PACK)
    prior=ledger(midroot/'receipts.sha256',mid['ledger'])
    prompts=files(confirm/'panels/ids.npy',confirm/'second-source-score-v1/panels/ids.npy')
    with np.load(BytesIO(bound_bytes(lang/'fit/maps.npz',MAP,2<<20)),allow_pickle=False) as z:
        fixed=np.stack([ranks_from_votes(s) for s in z['s']])
    ref={};records={};seen=set();last=0
    for tag,g,row,key,arm,role in roster:
        folder=root/tag
        r,w,a,b=[read(folder/(n+'.json'),pins[tag+'/'+n+'.json']) for n in NAMES]
        require(verify_scope(a,b,g,last,seen)=='finished' and b['peak']<=g<<30)
        seen.add(b['scope']);last=b['end'];verify_admission(GPU,r['idle'])
        require((r['gpu'],r['manifest'],r['map'],r['probe'],r['mc1']['pack'])==(GPU,MANIFEST,MAP,FIT,PACK))
        prompt=prompts[key,row];req=encode_request(prompt,4,'own')
        require(w['rc']==0 and w['request']==req and a['begin']<=w['launch']<w['events'][-1][1]<=b['end'])
        ev=score_events(w['launch'],w['events'],req,'own');require(ev==w['scores'])
        tokens=ev['tokens'];ids=prompt+tokens[:-1];n=len(ids)
        target=r if role=='oracle' else r['panels']['own']
        x,c=archive(folder/'own.npz',target['archive'],n)
        require(x[15:].argmax(1).tolist()==tokens and np.array_equal(c,micro_pages(c[...,::8]//8)))
        if arm=='fixed-retain':require(np.all(c==fixed[None,:,:]))
        result=records[tag]=dict(tokens=tokens,stop=ev['stop'],bits=bit_ids(x,c),scope=b['scope'],
            prompt_sha=sha256(np.array(prompt,dtype='<u2').tobytes()).hexdigest(),
            host_peak=b['peak'],calls=verify_calls(r['mc1']['calls'],len(tokens)))
        if role=='oracle':
            require(r['inputs']==ids and r['emitted']==tokens and r['mc1']['forwards']==[
                [16+j,mid['dense_bytes_per_forward']] for j in range(len(tokens))])
            y,p=archive(folder/'issued.npz',r['issued'],n)
            require(y[15:].argmax(1).tolist()==tokens and np.array_equal(p,micro_pages(p[...,::8]//8)) and
                    np.array_equal(y[-1].view('u4'),x[-1].view('u4')) and np.array_equal(p[-1],c[-1]))
            if arm=='fixed-retain':require(np.all(p==fixed[None,:,:]))
            ref[row,key,arm]=tokens,y,p
            continue
        oldtag=f'g{g}-physical-{key}';old=read(midroot/oldtag/'result.json',prior[oldtag+'/result.json'])
        base=mid['periods'][oldtag]
        all_miss=[base['prefill_file_h2d'],*base['warm_file_h2d'][:len(tokens)-1]]
        prediction=expected_traffic(c,all_miss)
        phases=physical(r,old,b,g,arm,ids,tokens,x,c,{'one_slot':{arm.split('-')[0]:prediction}})
        dense,y,p=ref[row,key,arm];match=aligned(dense,tokens,y,x,horizon=4);k=match['compared_positions']
        proof=compare_outputs(x[:k],c[:k],(y[:k],p[:k]))
        result.update(oracle=proof,trajectory=match,phases=phases,torch_reserved=r['peak_reserved'],
                      ordered_differences=[[t,i] for t in range(k) for i in range(32) if not np.array_equal(c[t,i],p[t,i])],
                      passed=trajectory_pass(match,proof,ordered=True) and all(v['forecast_match'] for v in phases))
    return dict(worker=WORKER,ledger=pin,prior=MID,scope_count=len(seen),periods=records,
                eligible_pairs=None if through is not None else eligible(records),timed=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','midroot','confirm','lang'):p.add_argument(k,type=Path)
    p.add_argument('pin');p.add_argument('--through',type=int)
    a=p.parse_args();print(json.dumps(audit(a.root,a.midroot,a.confirm,a.lang,a.pin,through=a.through),sort_keys=True,allow_nan=False))
