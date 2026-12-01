"""Gate one-block device residency against the cold three-slot physical run."""
import argparse
import json
from pathlib import Path
from audit_marian_bands import GPU,read,require
from audit_marian_encoder_host import audit as physical,manifests
from audit_marian_translation_clock import QUALIFIED
from harpq.marian_capacity import validate_admission
from harpq.marian_encoder_device import summarize_rows
from harpq.marian_encoder_stream import layout,shapes
from harpq.marian_full_stream import ME1,WMT_VIEW
from harpq.mixtral_wsl import verify_admission

PARENT='aebbc7c28225e6402692cf0d882026530891f1188cee28b1ce4cc91715c270f4'


def audit(study,qualified,prior,pin):
    gate=read(prior/'result.json',PARENT)
    require(physical(prior,qualified,gate['ledger'])==gate,'invalid physical parent')
    parent=manifests(prior,gate['ledger'],3)[2];control=gate['cells'][2]
    w,=manifests(study,pin,1);q=read(qualified/'verified.json',QUALIFIED)
    meta=read(qualified/'meta.json',q['meta']);verify_admission(GPU,w['idle'])
    require((w['gpu'],w['mode'],w['period'],w['retained_block'],w['torch'],w['cuda'],w['meta'],w['me1'],w['view'])
            ==(GPU,'stream',0,1,q['torch'],q['cuda'],q['meta'],ME1,WMT_VIEW)
            and w['cap']==4<<30 and w['swap']==0 and 0<w['host_peak']<=w['cap']
            and w['scope'].startswith('run-') and w['scope']!=parent['scope']
            and w['begin']<w['end'],'inadmissible worker')
    _,n,b=layout(shapes());seen=len(w['rows']);total=gate['sources']
    validate_admission(w['proof'],336<<20,seen,total)
    if seen or w['proof']['at']!='setup':
        require(w['vocab']==meta['vocab'] and w['policy']=='bypass' and w['retained']==control['retained']
                and seen<=len(w['arenas'])<=seen+int(seen<total)
                and all(x==[b+4095,n] for x in w['arenas']),'changed host arena, temporary slot or vocabulary')
    out=summarize_rows(w['rows'],parent['rows'][:seen],n,b)
    if seen==total:
        require((total,out['reads'],out['uploads'],out['gpu_hits'])==(256,516,1281,255)
                and out['decoder_file_h2d']==control['decoder_file_h2d'],'wrong completed traffic')
    return dict(parent=PARENT,ledger=pin,complete=seen==total,sources=seen,expected=total,
                steps=q['generated'] if seen==total else None,proof=w['proof'],host_peak=w['host_peak'],
                device_payload=n,control=control,**out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('study','qualified','prior'):p.add_argument(k,type=Path)
    p.add_argument('pin')
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
