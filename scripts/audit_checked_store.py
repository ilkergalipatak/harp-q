"""Compare candidate output-store policy to the measured same-binary extent baseline."""
import argparse
import json
from pathlib import Path
from audit_compact_budget import bound, read, require
from audit_model_phases import cuda_events
from audit_stage_source import model_arms
from harpq.integrity import sha256_file
from harpq.model_phases import activity_stats
from harpq.stage_source import matched_decode


def checked_store_activity(events,ledger,projections,old):
    """Fixed Mistral geometry: each warm decode chunk returns one 128-float slice."""
    chunks=ledger['chunks']
    stores=sum(k=='checked_store' for _,_,k,_ in events)
    inputs=sum(k=='finite' for _,_,k,_ in events)
    require((stores,inputs)==(chunks,projections),'missing store or input check')
    mapped=[(lo,hi,'finite' if k=='checked_store' else k,n) for lo,hi,k,n in events]
    dev=activity_stats(mapped,ledger,projections)
    for k,removed_bytes in [('d2d',128*4),('memset',4)]:
        require(dev['counts'].get(k,0)==old['counts'][k]-chunks and
                dev['bytes'].get(k,0)==old['bytes'][k]-removed_bytes*chunks,
                'unexplained device copy or reset count/volume')
    return dict(**dev,checked_stores=stores,input_checks=inputs)


def run(a):
    reference=read(bound(a.profile,'37cb5445266ea2f3060bec33c81935b655af1e3f3df521524f0e19a1f6f11d12'))
    off,on=map(sha256_file,(a.normal,a.candidate))
    require(off==reference['normal'] and off!=on,'wrong baseline or identical binaries')
    cases=[('packetStore'+label,'extent',on if label.startswith('On') else off)
           for label in ('OffA','OnA','OnB','OffB')]
    arms,warm,logits=model_arms(a,cases)
    require(logits==reference['logits'] and warm==reference['warm'],'unbound prior model')
    for name,_,_ in cases:
        u=read(a.root/name/'native.json');groups=u['extent_groups']
        require([g-p for g,p in zip(groups,[0]+groups[:-1],strict=True)]==reference['groups']
                and u['native_peaks']==read(a.root/cases[0][0]/'native.json')['native_peaks'],
                'different packet grouping or memory plan')
        arms[name]['native']=sha256_file(a.root/name/'native.json')
    pairs=[matched_decode(arms['packetStoreOff'+s]['decode_ns'],arms['packetStoreOn'+s]['decode_ns'])
           for s in 'AB']
    u=read(a.device/'native.json');v=read(a.root/'packetStoreOnB'/'native.json')
    require(u['capture']=='uncapped-first-decode-forward' and u['probe'] is None and
            all(u[k]==v[k] for k in ('ids','library','receipt','steps','occupied','extent_groups','logits',
                                     'source_mode','source_opens','kv_bytes')) and
            [e[1] for e in u['events']]==arms['packetStoreOnB']['tokens'] and
            u['events'][0][2]>read(a.root/'packetStoreOffB'/'native.json')['events'][-1][-1],
            'device capture model, clock, or traffic mismatch')
    bound(a.device/'logits.npy',logits)
    db=a.device/'warm.sqlite'
    device=checked_store_activity(cuda_events(db,extra_kernels={'StorePacketFinite':'checked_store'}),
                                  warm,224,reference['device'])
    return dict(arms=arms,pairs=pairs,passed=all(p['passed'] for p in pairs),normal=off,candidate=on,
                logits=logits,warm=warm,device=device,sqlite=sha256_file(db))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('prior','profile','ids','root','normal','candidate','device','output'):
        parser.add_argument('--'+k,type=Path,required=True)
    a=parser.parse_args();result=run(a)
    with a.output.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
    print(result['pairs'], 'gate:',result['passed'])
