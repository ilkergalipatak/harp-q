"""Warm time-to-token on two full-score-qualified placements and two real allocator limits."""
import argparse
import json
from pathlib import Path
from audit_marian_bands import read,require
from audit_marian_encoder_host import manifests,validate_host
from audit_marian_one_gpu import audit as qualification
from audit_marian_translation_clock import QUALIFIED,DOCS
from harpq.marian_encoder_device import clock_schedule,clock_witness
from harpq.marian_encoder_host import ttft_pass
from harpq.marian_encoder_stream import layout,shapes
from harpq.marian_full_stream import WMT_VIEW
from harpq.marian_translation_clock import check_visit,endpoints

LOWER='d8dc0c7cd73f6ea80629379a2f238a46d750fe8034436355680ae145e04a501e'


def audit(study,qualified,host,upper,lower,pin):
    gate=read(lower/'result.json',LOWER)
    require(all(w['complete'] for w in gate['cells']) and
            qualification(lower,qualified,host,gate['ledger'],upper)==gate,'unqualified placement or cap')
    q=read(qualified/'verified.json',QUALIFIED);meta=read(qualified/'meta.json',q['meta'])
    gold=read(qualified/'stream.json',q['arms']['stream']['pin'])['rows']
    ids,docs=zip(*read(study/'documents.json',DOCS),strict=True)
    require(list(ids)==[r['id'] for r in read(qualified/'free.json',WMT_VIEW)['rows']]
            and len(ids)==256 and len(set(docs))==170,'unregistered documents')
    _,n,b=layout(shapes());end=0;boot=None;scopes=set();cells=[]
    runs={mib:{False:[],True:[]} for mib in (320,336)}
    for i,w in enumerate(manifests(study,pin,8)):
        mib,kept,order=clock_schedule(i,len(ids))
        validate_host(w,'bypass',len(order),i,q,meta,mib=mib,max_peak=mib<<20)
        require(w['scope'] not in scopes and boot in (None,w['boot']) and end<=w['start']<w['ready']<w['end']
                and w['retained_block']==(1 if kept else None) and
                (w['peak'],w['reserved'])==(w['proof']['peak'],w['proof']['reserved']),'wrong worker or peak')
        scopes.add(w['scope']);boot=w['boot'];end=w['end'];last=w['ready'];ptr=None
        canon=[None]*len(ids);steps=calls=reads=copies=guest=0;decoder=[0,0]
        for j,(idx,row) in enumerate(zip(order,w['rows'],strict=True)):
            ptr,blocks=clock_witness(row,j,kept,ptr,n,b)
            sample=check_visit(row,gold[idx],dict(encode=blocks,decode=[]),ids[idx],last,end)
            last=row['emissions'][-1];calls+=len(row['ids'])*6
            if j<2:continue
            canon[idx]=sample;steps+=len(row['ids']);guest+=row['guest']
            reads+=sum(x[1]>0 for x in blocks);copies+=sum(x[2]>0 for x in blocks)
            for k,v in enumerate(row['file_h2d']):decoder[k]+=v
        require(all(v is not None for v in canon) and steps==q['generated'] and calls==w['unpack_calls']
                and (reads,copies)==((512,1280) if kept else (768,1536))
                and decoder==q['arms']['stream']['decoder_file_h2d'],'different measured work')
        runs[mib][kept].append(canon)
        cells.append(dict(cap=mib,kept=kept,reads=reads,uploads=copies,file=reads*b,h2d=copies*n,guest=guest,
                          decoder_file_h2d=decoder,host_peak=w['host_peak'],peak=w['peak'],reserved=w['reserved'],
                          setup_ms=(w['ready']-w['start'])/1e6))
    metrics={}
    for mib,pair in runs.items():
        v=endpoints(pair[False],pair[True],docs)
        for r in v.values():r['control']=r.pop('resident');r['candidate']=r.pop('stream')
        metrics[str(mib)]=v
    return dict(physical=LOWER,ledger=pin,cells=cells,metrics=metrics,steps=q['generated'],
                joint_ttft=ttft_pass([v['ttft'] for v in metrics.values()]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('study','qualified','host','upper','lower'):p.add_argument(k,type=Path)
    p.add_argument('pin')
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
