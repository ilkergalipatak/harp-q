"""Report every preregistered pair, including failures and divergences from the eight-way screen."""
import argparse
from pathlib import Path

from audit_history_verify32 import MEASURED,anchor,bound,observations,read
from budget_scope import save
from harpq.confirmation import first_difference,gate,paired_scores
from harpq.history_lookup import PANEL_ROWS,confirmation_cases
from history_verify32 import name

PANEL='7ee7caaa3df74b0b57d0d6ba46dff645f1186f816dc54edcecd2e3b1a7524e25'


def audit(a):
    prior=read(bound(a.proof/'measured.json',MEASURED))['rows']
    panel=read(bound(a.panel,PANEL));runs={};pairs={};live={}
    for row,lane,k,rec,tokens,scores in observations(a,confirmation_cases(),anchor(a,prior),retain_failures=True):
        runs[k]=rec
        if tokens is not None:
            rec.update(tokens=tokens,cohort_first_difference=first_difference(panel['records'][str(row)]['tokens'],tokens))
            live[lane]=scores
        sk,vk=[name(row,l,'A') for l in ('serial','verify')]
        if sk not in runs or vk not in runs:continue
        s,v=runs[sk],runs[vk]
        if 'failure' in s or 'failure' in v:
            pairs[str(row)]=dict(failure=[key for key in (sk,vk) if 'failure' in runs[key]])
        else:
            matched=paired_scores(s['tokens'],v['tokens'],live['serial'],live['verify'])
            t,u=s['completion_ns'],v['completion_ns']
            pairs[str(row)]=dict(serial_ns=t,verify_ns=u,equal=matched['equal'],scores=matched,
                reduction_pct=100*(t-u)/t,passes_saved=s['decode_passes']-v['decode_passes'],
                bytes_saved={q:s['traffic'][q]-v['traffic'][q] for q in ('aligned_bytes','logical_bytes','h2d_bytes')})
        live.clear()
    return dict(panel=PANEL,rows=list(PANEL_ROWS),runs=runs,pairs=pairs,decision=gate(pairs))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','ids','proof','panel','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();save(a.out,audit(a))
