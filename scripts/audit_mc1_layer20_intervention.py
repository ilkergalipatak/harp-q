"""Audit the actual one-band exchange and its freely computed downstream consequences."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from audit_mc1_quarter import (GPU, MID, NAMES, aligned, archive, compare_outputs, expected_traffic,
    ledger, physical, read, require, score_events, verify_admission, verify_calls, verify_scope)
from harpq.lazy_experts import bound_bytes
from harpq.mc1_layer20_intervention import ARMS, Boundary
from harpq.mc1_quarter_probe import DENSE, PHYSICAL
from harpq.mistral_quality import token_losses
from harpq.physical_cohort import panel
from harpq.qlayer import micro_pages
from harpq.selector_witness import contrast, describe

WORKER='5a9fd9e06fbb257a3b958b761ba5c87f1f0eb1d5bde19e08040829e956685a71'
PRIOR='7994c44ce82182d939017f54672356224bc42d0453df3841fa378d7350b67059'


def capture(folder, rec):
    with np.load(BytesIO(bound_bytes(folder/'selector.npz',rec['quarter_capture'],1<<20)),allow_pickle=False) as z:
        fields=('gate','perm','energy','bands')
        require(set(z.files)=={f't8l{i}_{k}' for i in range(19,23) for k in fields})
        return {i:tuple(z[f't8l{i}_{k}'] for k in fields) for i in range(19,23)}


def audit(work, prior, midroot, play, pin):
    tags=[f'g2-{arm}-play' for arm in ARMS]
    new=ledger(work/'receipts.sha256',pin);old=ledger(prior/'receipts.sha256',PRIOR)
    require(set(new)=={'worker.tgz'}|{f'{t}/{k}.json' for k in NAMES for t in tags}
            and new['worker.tgz']==WORKER)
    bound_bytes(work/'worker.tgz',WORKER,1<<20)
    def record(study,pins,tag,key='result'):
        path=f'{tag}/{key}.json'
        return read(study/path,pins[path])
    ref=record(prior,old,DENSE);base=record(prior,old,PHYSICAL)
    dx,dc=archive(prior/DENSE/'issued.npz',ref['issued'],19)
    bx,bc=archive(prior/PHYSICAL/'own.npz',base['panels']['own']['archive'],19)
    dr=capture(prior/DENSE,ref);br=capture(prior/PHYSICAL,base)
    history=panel(play,'play')[64]
    mid=read(midroot/'verified.json',MID)['periods']['g2-physical-play']
    prior_wire=record(prior,old,PHYSICAL,'stream')
    prior_ends=[record(prior,old,t,'scope-end') for t in (DENSE,PHYSICAL)]
    last=max(b['end'] for b in prior_ends);used={b['scope'] for b in prior_ends}
    out={}
    for arm,t in zip(ARMS,tags,strict=True):
        folder=work/t
        r,w,a,b=[record(work,new,t,k) for k in NAMES]
        require(verify_scope(a,b,2,last,used)=='finished');used.add(b['scope']);last=b['end']
        verify_admission(GPU,r['idle'])
        require(all(r[k]==base[k] for k in ('gpu','manifest','package','probe','map','mode','budget','placement'))
                and r['mc1']['pack']==base['mc1']['pack']
                and w['request']==prior_wire['request'] and w['rc']==0
                and a['begin']<=w['launch']<w['events'][-1][1]<=last)
        ev=score_events(w['launch'],w['events'],w['request'],'own');require(ev==w['scores'])
        tok=ev['tokens']; n=15+len(tok)
        verify_calls(r['mc1']['calls'],len(tok))
        x,c=archive(folder/'own.npz',r['panels']['own']['archive'],n)
        require(np.array_equal(c,micro_pages(c[...,::8]//8)) and x[15:].argmax(1).tolist()==tok)
        plan=expected_traffic(c,[mid['prefill_file_h2d'],*mid['warm_file_h2d'][:len(tok)-1]])
        phases=physical(r,base,b,2,'dynamic-retain',history[:16].tolist()+tok[:-1],tok,x,c,{'one_slot':{'dynamic':plan}})
        require(all(v['forecast_match'] for v in phases))
        got=capture(folder,r); hook=Boundary(arm,history[:16],4)
        applied=hook.apply(8,20,got[20][3]); require(hook.receipt()==r['boundary'])
        require(np.array_equal(micro_pages(applied),c[8,20]))
        require(np.array_equal(c[:8],bc[:8]) and np.array_equal(x[:8].view('u4'),bx[:8].view('u4'))
                and np.array_equal(c[:16,:20],bc[:16,:20])
                and np.array_equal(c[9:16,20],bc[9:16,20]))
        if arm=='sham':
            require(np.array_equal(c,bc) and np.array_equal(x.view('u4'),bx.view('u4')))
            for u,v in zip([r['panels']['own']['prefill'],*r['panels']['own']['steps']],
                           [base['panels']['own']['prefill'],*base['panels']['own']['steps']],strict=True):
                require(u.keys()==v.keys() and all(u[k]==v[k] for k in v if k not in ('ns','guest_read_bytes')))
        for i in range(19,23):
            require(np.array_equal(got[i][1],br[i][1]))
            if arm=='sham' or i<=20:require(all(np.array_equal(l,j) for l,j in zip(got[i],br[i],strict=True)))
            describe(*got[i],micro_pages(got[i][3]) if i==20 else c[8,i])
        align=aligned(ref['emitted'],tok,dx,x,horizon=4); common=align['compared_positions']
        proof=compare_outputs(x[:common],c[:common],(dx[:common],dc[:common]))
        target=history[None,1:17]
        delta=(token_losses(x[None,:16],target)-token_losses(dx[None,:16],target))[0]
        def margin(row):return float(row[2][398]-row[2][75])
        out[arm]=dict(scope=b['scope'],host_peak=b['peak'],torch_reserved=r['peak_reserved'],
            tokens=tok,trajectory=align,issued=proof,phases=phases,receipt=r['boundary'],
            next_set_matches=bool(np.array_equal(np.sort(c[8,21]),np.sort(dc[8,21]))),
            next_order_matches=bool(np.array_equal(c[8,21],dc[8,21])),
            next_margin=margin(got[21]),next_dense_margin=margin(dr[21]),
            next_vs_dense=contrast(dr[21],got[21]),mean_target_delta=float(delta.mean()),
            max_abs_target_delta=float(np.abs(delta).max()),highest_target_delta_position=int(np.abs(delta).argmax()))
    return dict(ledger=pin,parent_probe=PRIOR,worker=WORKER,periods=out,timing=False,deployable=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('work','prior','midroot','play'):p.add_argument(k,type=Path)
    p.add_argument('pin')
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
