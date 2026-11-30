"""Descriptive length intervention after a failed prefill page-set comparison."""
from argparse import ArgumentParser
import json
from pathlib import Path

from audit_micro_teacher import archive, compare_outputs, first_row, ledger, read, require, verify_scope
from audit_micro_wire import GPU,MAP,FIT,MANIFEST,verify_admission


def audit(root,pin,primary,primary_pin,ref):
    records=ledger(root/'receipts.sha256',pin);original=ledger(primary/'receipts.sha256',primary_pin)
    tags=['g4-oracle-wiki','g4-oracle-play'];prev=0;seen=set();out={}
    require(set(records)=={f'{t}/{k}.json' for t in tags for k in ('scope-start','scope-end','result')})
    for tag in tags:
        key=tag.rsplit('-',1)[1]; d=root/tag
        def get(k):return read(d/(k+'.json'),records[f'{tag}/{k}.json'])
        a,b,r=get('scope-start'),get('scope-end'),get('result')
        require(verify_scope(a,b,4,prev,seen)=='finished' and b['peak']<=4<<30)
        prev=b['end'];seen.add(b['scope']);verify_admission(GPU,r['idle'])
        panel=ref if key=='wiki' else ref/'second-source-score-v1'
        require(r['inputs']==first_row(panel/'panels/ids.npy',key)[:16] and
                (r['gpu'],r['map'],r['probe'],r['manifest'])==(GPU,MAP,FIT,MANIFEST))
        short=archive(d/'teacher.npz',r['archive'],16)
        old=read(primary/tag/'result.json',original[f'{tag}/result.json'])
        require(old['inputs'][:16]==r['inputs'])
        long=tuple(v[:16] for v in archive(primary/tag/'teacher.npz',old['archive'],64))
        comparisons={'dense16_vs_dense64':compare_outputs(*short,long)}
        for g in (2,4):
            t=f'g{g}-physical-{key}';phys=read(primary/t/'result.json',original[f'{t}/result.json'])
            x,c=archive(primary/t/'teacher.npz',phys['panels']['teacher']['archive'],64)
            for label,target in [('dense16',short),('dense64',long)]:
                comparisons[f'g{g}_vs_{label}']=compare_outputs(x[:16],c[:16],target)
        out[key]=comparisons
    return dict(primary=primary_pin,prefix=pin,cases=out)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('pin')
    p.add_argument('primary',type=Path);p.add_argument('primary_pin');p.add_argument('confirmation',type=Path)
    a=p.parse_args();print(json.dumps(audit(a.study,a.pin,a.primary,a.primary_pin,a.confirmation),sort_keys=True))
