"""Only compare TTFT for qualified, bounded host tiers doing the same translation."""
import argparse
import json
from pathlib import Path
from audit_marian_bands import read,require
from audit_marian_encoder_host import audit as physical,blocks_for,manifests,validate_host
from audit_marian_translation_clock import QUALIFIED,DOCS
from harpq.marian_encoder_host import POLICIES,host_schedule,ttft_pass
from harpq.marian_encoder_stream import layout,shapes
from harpq.marian_full_stream import WMT_VIEW
from harpq.marian_translation_clock import check_visit,endpoints


def audit(study,qualified,prior,pin,prior_pin):
    gate=read(prior/'result.json',prior_pin);require(physical(prior,qualified,gate['ledger'])==gate,'unqualified cache')
    q=read(qualified/'verified.json',QUALIFIED);meta=read(qualified/'meta.json',q['meta'])
    base=read(qualified/'stream.json',q['arms']['stream']['pin'])
    ids,docs=zip(*read(study/'documents.json',DOCS),strict=True)
    require([x['id'] for x in read(qualified/'free.json',WMT_VIEW)['rows']]==list(ids)
            and len(ids)==256 and len(set(docs))==170,'different document panel')
    _,n,b=layout(shapes());end=0;boot=None;scopes=set();cells=[];runs={p:[] for p in POLICIES}
    for i,w in enumerate(manifests(study,pin,6)):
        policy,order=host_schedule(i,len(ids));validate_host(w,policy,len(order),i,q,meta)
        require(w['scope'] not in scopes and (boot is None or w['boot']==boot) and
                end<=w['start']<w['ready']<w['end'],'reused, clipped or overlapping clock')
        require((w['peak'],w['reserved'])==(w['proof']['peak'],w['proof']['reserved']),'wrong GPU ledger')
        scopes.add(w['scope']);end=w['end'];boot=w['boot'];last=w['ready']
        canonical=[None]*len(ids);steps=calls=reads=h2d=guest=0;decoder=[0,0]
        for j,(idx,row) in enumerate(zip(order,w['rows'],strict=True)):
            events,blocks=blocks_for(policy,j,n,b)
            require(row['host']==events,'wrong retained slot or source')
            sample=check_visit(row,base['rows'][idx],dict(encode=blocks,decode=[]),ids[idx],last,end)
            last=row['emissions'][-1];calls+=len(row['ids'])*6
            if j<2:continue
            canonical[idx]=sample;steps+=len(row['ids']);guest+=row['guest']
            reads+=sum(bool(x[1]) for x in blocks);h2d+=sum(x[2] for x in blocks)
            for k,x in enumerate(row['file_h2d']):decoder[k]+=x
        require(all(x is not None for x in canonical) and steps==q['generated'] and calls==w['unpack_calls']
                and reads==(768 if policy=='bypass' else 1536) and h2d==q['arms']['stream']['encoder_file_h2d'][1]
                and decoder==q['arms']['stream']['decoder_file_h2d'],'wrong scored panel or optional bytes')
        runs[policy].append(canonical)
        cells.append(dict(policy=policy,setup_ms=(w['ready']-w['start'])/1e6,reads=reads,file=reads*b,h2d=h2d,
                          guest=guest,decoder_file_h2d=decoder,host_peak=w['host_peak'],gpu_peak=w['peak'],
                          gpu_reserved=w['reserved'],retained=w['retained']))
    metrics={}
    for ctrl in ('zero','lru'):
        z=endpoints(runs[ctrl],runs['bypass'],docs)
        for r in z.values():
            r['control']=r.pop('resident');r['candidate']=r.pop('stream')
        metrics[ctrl]=z
    return dict(physical=prior_pin,ledger=pin,cells=cells,metrics=metrics,steps_per_period=q['generated'],
                ttft_gate=ttft_pass([r['ttft'] for r in metrics.values()]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('study','qualified','prior'):p.add_argument(k,type=Path)
    p.add_argument('pin');p.add_argument('prior_pin')
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
