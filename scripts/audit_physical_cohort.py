"""Audit the registered first slice, without transferring a dense confidence bound to it."""
import argparse,json
from pathlib import Path

import numpy as np

from audit_micro_teacher import QUALITY_PINS,check_policy,ledger,read,require,row_loss,verify_scope
from audit_micro_wire import GPU,verify_admission
from audit_mistral_block64 import verified_row
from audit_page_clamp import PRIOR
from harpq.lazy_experts import bound_bytes
from harpq.physical_cohort import bill,input_view,jobs,panel,pilot_summary

FREEZE='b9127fb2bfeaa4f7961828174ce5b9b3286d1bcef886e01fed95c28944ef4c2b'


def audit(root,study,pin):
    plan=read(study/'freeze.json',FREEZE)
    case=jobs();tags=[f'g{g}-slice{i:03d}-{k}' for g,k,i in case]
    require(plan['jobs']==[list(v) for v in case] and plan['joint_incompatible'])
    pins=ledger(study/'receipts.sha256',pin);require(set(pins)=={
        t+'/'+s+'.json' for t in tags for s in ('result','scope-start','scope-end')})
    old=root/'teacher64-v1';prior=ledger(old/'receipts.sha256',PRIOR)
    folders={'wiki':root,'play':root/'second-source-score-v1'}
    ids={k:panel(d/'panels/ids.npy',k) for k,d in folders.items()}
    previous=0;scopes=set();cells={};pairs={};budget_equal={};rows={}
    for (g,key,i),tag in zip(case,tags,strict=True):
        d=study/tag;src=folders[key]
        start,stop=[read(d/(s+'.json'),pins[tag+'/'+s+'.json']) for s in ('scope-start','scope-end')]
        require(verify_scope(start,stop,g,previous,scopes)=='finished' and stop['peak']<=g<<30)
        previous=stop['end'];scopes.add(stop['scope'])
        r=json.loads(bound_bytes(d/'result.json',pins[tag+'/result.json'],2<<20))
        check_policy(r);verify_admission(GPU,r['idle'])
        pt=f'g{g}-physical-{key}';a=read(old/pt/'result.json',prior[pt+'/result.json'])
        x,c,info=verified_row(d,r,a,g,stop,input_view(ids,g,key,i),True)
        pair=f'{key}/{i}'
        if pair in pairs:
            y,p=pairs.pop(pair)
            budget_equal[pair]=dict(scores=bool(np.array_equal(x.view('u4'),y.view('u4'))),
                                     ranks=bool(np.array_equal(c,p)))
        else:pairs[pair]=x,c
        q=read(src/'quality.json',QUALITY_PINS['wikitext' if key=='wiki' else 'shakespeare'])
        b,j=divmod(i,64)
        static=read(src/f'external-{b}/result.json',q['pins'][2*b])
        dynamic=read(src/f'micro-{b}/result.json',q['pins'][2*b+1])
        require(static['panel']==dynamic['panel'] and len(static['windows'])==len(dynamic['windows']['micro'])==64)
        losses=[row_loss(x,ids[key][i].tolist()),dynamic['windows']['micro'][j],static['windows'][j]]
        info.update(physical_nll=losses[0],dense_nll=losses[1],external_nll=losses[2])
        rows.setdefault(f'g{g}/{key}',[]).append(losses);cells[tag]=info
    total=[sum(v['file_h2d'][j] for v in cells.values()) for j in (0,1)]
    require(not pairs and len(budget_equal)==8 and total==bill(16))
    by={k:pilot_summary(v) for k,v in rows.items()};same=all(all(v.values()) for v in budget_equal.values())
    return dict(freeze=FREEZE,ledger=pin,periods=cells,cross_budget=budget_equal,source_caps=by,total_file_h2d=total,
                pilot_fidelity=same and all(v['faithful'] for v in by.values()),full_quality_evaluated=False,
                full_expansion=False,latency_claim=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('study',type=Path)
    p.add_argument('pin');a=p.parse_args();print(json.dumps(audit(a.root,a.study,a.pin),sort_keys=True,allow_nan=False))
