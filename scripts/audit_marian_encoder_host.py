"""Replay physical host slot and H2D residency against the sealed WMT score histories."""
import argparse
import json
from pathlib import Path
from audit_marian_bands import GPU,read,require
from audit_marian_translation_clock import QUALIFIED
from harpq.integrity import sha256_file
from harpq.marian_capacity import validate_admission,fingerprint
from harpq.marian_encoder_host import POLICIES,visit_pattern
from harpq.marian_encoder_stream import layout,shapes
from harpq.marian_full_stream import WMT_VIEW,ME1
from harpq.mixtral_wsl import verify_admission


def manifests(study,pin,count):
    p=study/'periods.sha256';require(sha256_file(p)==pin,'wrong ledger')
    lines=[l.split() for l in p.read_text().splitlines()]
    require([name for _,name in lines]==[f'p{i}.json' for i in range(count)]
            and len({h for h,_ in lines})==count,'wrong worker roster')
    return [read(study/name,h) for h,name in lines]


def validate_host(w,policy,visits,idx,q,meta,*,mib=336,max_peak=None):
    _,n,b=layout(shapes());verify_admission(GPU,w['idle'])
    require((w['mode'],w['policy'],w['period'],w['gpu'],w['view'],w['meta'],w['me1'],w['vocab'],w['torch'],w['cuda'])==
            ('stream',policy,idx,GPU,WMT_VIEW,q['meta'],ME1,meta['vocab'],q['torch'],q['cuda'])
            and w['cap']==4<<30 and w['swap']==0 and 0<w['host_peak']<=w['cap']
            and w['scope'].startswith('run-'),'inadmissible worker')
    validate_admission(w['proof'],mib<<20,visits,visits)
    limit=q['arms']['stream']['allocated'] if max_peak is None else max_peak
    require(w['proof']['peak']<=limit and w['arenas']==[[b+4095,n]]*visits
            and w['retained']==(0 if policy=='zero' else 3*b+4095),'wrong host or GPU arena')


def blocks_for(policy,j,n,b):
    events=visit_pattern(policy,j,b)
    return events,[[i,f,n] for i,f,_ in events]


def audit(study,qualified,pin):
    q=read(qualified/'verified.json',QUALIFIED);meta=read(qualified/'meta.json',q['meta'])
    ids=[x['id'] for x in read(qualified/'free.json',WMT_VIEW)['rows']]
    base=read(qualified/'stream.json',q['arms']['stream']['pin']);_,n,b=layout(shapes())
    scopes=set();boot=None;end=0;cells=[]
    for idx,w in enumerate(manifests(study,pin,3)):
        policy=POLICIES[idx];validate_host(w,policy,len(ids),idx,q,meta)
        require(w['scope'] not in scopes and (boot is None or boot==w['boot']) and
                end<=w['begin']<w['end'],'overlap or reused scope')
        scopes.add(w['scope']);boot=w['boot'];end=w['end']
        reads=h2d=guest=guest_decode=steps=0;decoder=[0,0]
        for j,(row,ident,ref) in enumerate(zip(w['rows'],ids,base['rows'],strict=True)):
            events,blocks=blocks_for(policy,j,n,b);f=row['flow']
            require(row['id']==ident and row['sha']==fingerprint(ref) and row['file_h2d']==ref['file_h2d']
                    and f['host']==events and f['encode']==blocks and not f['decode'] and f['arena_after']==0
                    and f['guest_encode']>=sum(x[1] for x in blocks) and f['guest_decode']>=row['file_h2d'][0],
                    'different score/ID/decoder packets, physical source or encoder arena')
            reads+=sum(bool(x[1]) for x in blocks);h2d+=sum(x[2] for x in blocks)
            guest+=f['guest_encode'];guest_decode+=f['guest_decode'];steps+=len(ref['ids'])
            for k,size in enumerate(row['file_h2d']):decoder[k]+=size
        require(steps==q['generated'] and decoder==q['arms']['stream']['decoder_file_h2d']
                and reads==(771 if policy=='bypass' else 1536) and h2d==q['arms']['stream']['encoder_file_h2d'][1],
                'different panel or byte bill')
        cells.append(dict(policy=policy,reads=reads,hits=len(ids)*6-reads,file=reads*b,h2d=h2d,
                          guest_source=guest,guest_decode=guest_decode,decoder_file_h2d=decoder,steps=steps,
                          retained=w['retained'],staging=b+4095,payload_slot=n,host_peak=w['host_peak'],
                          gpu_peak=w['proof']['peak'],gpu_reserved=w['proof']['reserved']))
    return dict(qualified=QUALIFIED,ledger=pin,sources=len(ids),exact=True,cells=cells)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path)
    p.add_argument('qualified',type=Path);p.add_argument('pin')
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
