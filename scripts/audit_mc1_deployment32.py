"""Deployment quality evidence; a shortened worker must first reproduce its physical parent."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_mc1_quarter import (FIT,GPU,MANIFEST,MAP,MID,NAMES,PACK,archive,bit_ids,encode_request,
    expected_traffic,physical,read,require,score_events,verify_admission,verify_calls,verify_scope)
from harpq.lazy_experts import bound_bytes
from harpq.mc1_deployment32 import cases,tapes
from harpq.qlayer import micro_pages

QUAL='a66b0808d2778da668fcc6bcb30b677baf3ee7db8260747458e8698777b49b36'
PARENT='g2-q064-dynamic-retain-physical-play'


def index(path,pin):
    rows=[s.split() for s in bound_bytes(path,pin,96<<10).decode().splitlines()]
    pins={name:h for h,name in rows}
    require(len(pins)==len(rows))
    return pins


def panel_inputs(confirm):
    return tapes(confirm/'panels/ids.npy',confirm/'second-source-score-v1/panels/ids.npy')


def observe(work,tag,pins,prompt,base,all_miss,last,seen):
    r,w,a,b=[read(work/tag/(k+'.json'),pins[f'{tag}/{k}.json']) for k in NAMES]
    require(verify_scope(a,b,2,last,seen)=='finished' and b['peak']<=2<<30)
    verify_admission(GPU,r['idle'])
    require((r['gpu'],r['manifest'],r['map'],r['probe'],r['mc1']['pack'])==(GPU,MANIFEST,MAP,FIT,PACK)
            and not any(k in r for k in ('boundary','quarter_capture','page_clamp','fixed_bands','layer_replay')))
    require(w['rc']==0 and w['request']==encode_request(prompt,1,'own') and
            a['begin']<=w['launch']<w['events'][-1][1]<=b['end'])
    ev=score_events(w['launch'],w['events'],w['request'],'own')
    require(ev==w['scores'] and len(ev['tokens'])==1 and verify_calls(r['mc1']['calls'],1)==32)
    p=r['panels']['own'];x,c=archive(work/tag/'own.npz',p['archive'],16)
    require(p['steps']==[] and np.array_equal(c,micro_pages(c[...,::8]//8)) and x[-1:].argmax(1).tolist()==ev['tokens'])
    pred=expected_traffic(c,[all_miss])
    phase,=physical(r,base,b,2,'dynamic-retain',prompt,ev['tokens'],x,c,{'one_slot':{'dynamic':pred}})
    require(phase['forecast_match'])
    return dict(scope=b['scope'],end=b['end'],host_peak=b['peak'],reserved=r['peak_reserved'],
                bits=bit_ids(x,c),phase=phase,token=ev['tokens'][0]),p['prefill'],x,c


def parent(qual,midroot):
    q=read(qual/'verified.json',QUAL)
    pins=index(qual/'receipts.sha256',q['ledger'])
    base=read(qual/PARENT/'result.json',pins[PARENT+'/result.json'])
    end=read(qual/PARENT/'scope-end.json',pins[PARENT+'/scope-end.json'])
    all_miss=read(midroot/'verified.json',MID)['periods']['g2-physical-play']['prefill_file_h2d']
    return q,base,end,all_miss


def sentinel(work,qual,midroot,confirm,pin):
    q,base,end,all_miss=parent(qual,midroot)
    (tag,key,row),=cases('sentinel')
    pins=index(work/'sentinel.sha256',pin)
    require(set(pins)=={'worker.tgz'}|{f'{tag}/{k}.json' for k in NAMES})
    bound_bytes(work/'worker.tgz',pins['worker.tgz'],1<<20)
    prompt=panel_inputs(confirm)[key][row,:16].tolist()
    rec,f,x,c=observe(work,tag,pins,prompt,base,all_miss,end['end'],{end['scope']})
    old=base['panels']['own']; y,z=archive(qual/PARENT/'own.npz',old['archive'],19)
    require(bit_ids(y,z)==q['periods'][PARENT]['bits'] and bit_ids(y[:16],z[:16])==rec['bits'])
    baseline=old['prefill']
    require(f.keys()==baseline.keys() and all(f[k]==baseline[k] for k in baseline if k not in ('ns','guest_read_bytes')))
    return dict(parent=QUAL,ledger=pin,worker=pins['worker.tgz'],exact=True,**rec)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('work','qual','midroot','confirm'):p.add_argument(k,type=Path)
    p.add_argument('pin')
    print(json.dumps(sentinel(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
