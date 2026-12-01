"""Reconcile two preselected live HARP-Q histories to the same documents in the 64-row screen."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_mistral_gate_history import physical_periods
from audit_qcompact import archive,require
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_history import jobs
from harpq.mistral_transfer import INPUTS,SCREEN,source


def verify(live,refs,screen,primary,primary_sha,ledger_sha):
    first=json.loads(bound_bytes(primary,primary_sha,32768))
    wire,labels=source(screen)
    require(first['quality_only'] and (sha256(wire).hexdigest(),first['inputs'],first['screen'])==(INPUTS,INPUTS,SCREEN)
            and first['documents']==64 and first['paired_decode_targets']==3072)
    ids=np.column_stack((np.frombuffer(wire,'<i4').reshape(64,64)[:,0],labels))
    manifests={a:json.loads(bound_bytes(refs/a/'result.json',first['records_sha256'][f'{a}/result.json'],2<<20))
               for a in ('control','fit')}
    def reference(a,i):return archive(refs/a/f'r{i:02}.npz',manifests[a]['archives'][str(i)],64)
    lines=bound_bytes(live/'receipts.sha256',ledger_sha,4096).decode().splitlines()
    pins={p:h for h,p in (v.split() for v in lines)}
    require(len(pins)==len(lines)==12 and set(pins)=={f'r{i:02}-{a}/{name}.json' for i,a in jobs()
            for name in ('scope-start','scope-end','result')})
    def read(p):return json.loads(bound_bytes(live/p,pins[p],2<<20))
    losses={str(i):{} for i in (0,63)}
    periods=physical_periods(live,read,ids,reference,losses)
    return dict(screen=SCREEN,inputs=INPUTS,primary_sha256=primary_sha,ledger=ledger_sha,
                qualified=all(p['fidelity']['pass'] for p in periods.values()),periods=periods,
                suffix_nll={i:{a:float(np.mean(n[16:])) for a,n in row.items()} for i,row in losses.items()},
                unique_documents=2,physical_decode_steps=192,more_independent_targets=0,timing=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('live','refs','screen','primary','out'):p.add_argument(k,type=Path)
    for k in ('primary_sha','ledger_sha'):p.add_argument(k)
    a=p.parse_args();result=verify(a.live,a.refs,a.screen,a.primary,a.primary_sha,a.ledger_sha)
    with a.out.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
