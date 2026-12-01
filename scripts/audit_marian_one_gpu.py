"""Gate one-block device residency against the cold three-slot physical run."""
import argparse
import json
from pathlib import Path
from audit_marian_bands import GPU,read,require
from audit_marian_encoder_host import audit as physical,manifests
from audit_marian_translation_clock import QUALIFIED
from harpq.marian_capacity import validate_admission
from harpq.marian_encoder_device import lower_schedule,summarize_rows
from harpq.marian_encoder_stream import layout,shapes
from harpq.marian_full_stream import ME1,WMT_VIEW
from harpq.mixtral_wsl import verify_admission

PARENT='aebbc7c28225e6402692cf0d882026530891f1188cee28b1ce4cc91715c270f4'
UPPER='bd0fff72086ebc835125f3f69a4b299353c7cdf25ea8ff605c84497da9fda0d6'


def reference(qualified,prior):
    gate=read(prior/'result.json',PARENT)
    require(physical(prior,qualified,gate['ledger'])==gate,'invalid physical parent')
    parent=manifests(prior,gate['ledger'],3)[2];control=gate['cells'][2]
    q=read(qualified/'verified.json',QUALIFIED)
    return q,read(qualified/'meta.json',q['meta']),parent,control,gate['sources']


def worker(w,q,meta,parent,control,total,*,mib,idx,kept):
    verify_admission(GPU,w['idle'])
    require((w['gpu'],w['mode'],w['period'],w['retained_block'],w['torch'],w['cuda'],w['meta'],w['me1'],w['view'])
            ==(GPU,'stream',idx,1 if kept else None,q['torch'],q['cuda'],q['meta'],ME1,WMT_VIEW)
            and w['cap']==4<<30 and w['swap']==0 and 0<w['host_peak']<=w['cap']
            and w['scope'].startswith('run-') and w['scope']!=parent['scope']
            and w['begin']<w['end'],'inadmissible worker')
    _,n,b=layout(shapes());seen=len(w['rows'])
    validate_admission(w['proof'],mib<<20,seen,total)
    if seen or w['proof']['at']!='setup':
        require(w['vocab']==meta['vocab'] and w['policy']=='bypass' and w['retained']==control['retained']
                and seen<=len(w['arenas'])<=seen+int(seen<total)
                and all(x==[b+4095,n] for x in w['arenas']),'changed host arena, temporary slot or vocabulary')
    out=summarize_rows(w['rows'],parent['rows'][:seen],n,b,kept=kept)
    if seen==total:
        expected=(256,516,1281,255) if kept else (256,771,1536,0)
        require((total,out['reads'],out['uploads'],out['gpu_hits'])==expected
                and out['decoder_file_h2d']==control['decoder_file_h2d'],'wrong completed traffic')
    return dict(complete=seen==total,sources=seen,expected=total,
                steps=q['generated'] if seen==total else None,proof=w['proof'],host_peak=w['host_peak'],
                device_payload=n if kept else 0,control=control,**out)


def audit(study,qualified,prior,pin,lower_parent=None):
    ref=reference(qualified,prior)
    if lower_parent is None:
        w,=manifests(study,pin,1)
        return dict(parent=PARENT,ledger=pin,**worker(w,*ref,mib=336,idx=0,kept=True))
    upper=read(lower_parent/'result.json',UPPER)
    require(upper['complete'] and audit(lower_parent,qualified,prior,upper['ledger'])==upper,'336 MiB gate failed')
    ws=manifests(study,pin,2)
    require(ws[0]['scope']!=ws[1]['scope'] and ws[0]['boot']==ws[1]['boot'] and
            ws[0]['end']<=ws[1]['begin'],'overlapping or repeated lower workers')
    cells=[]
    for i,w in enumerate(ws):
        cap,kept=lower_schedule(i)
        cells.append(worker(w,*ref,mib=cap,idx=i,kept=kept))
    return dict(parent=UPPER,ledger=pin,cells=cells)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('study','qualified','prior'):p.add_argument(k,type=Path)
    p.add_argument('pin')
    p.add_argument('--lower-parent',type=Path)
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
