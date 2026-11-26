"""Replay the frozen fourth-stage screen, verify raw GPU witnesses and count real row unions."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from budget_scope import save
from embedding_row_pilot import require
from harpq.group_balance import CAL_SHA
from harpq.integrity import sha256_file
from harpq.repaired_envelope import DEMAND_TABLE, PACKAGE
from harpq.row_refine import compare_rows, decide, union_four
from mlp_stream_pilot import PANEL, PROOF, SUMMARY, bound, read
from packet_clock import PINS
from score_row_refine import WITNESS, prices


def ranked(s):
    # Lexicographic score and row number, independent of stable argsort in the evaluator.
    return np.lexsort((np.broadcast_to(np.arange(32),s.shape),-s),axis=-1)[...,:16]


def replay(energy,pred):
    true=energy.astype(np.float64);true/=true.sum(-1,keepdims=True)
    est=pred.astype(np.float64);est/=est.sum(-1,keepdims=True)
    fit=true[:32].mean((0,1));gain=np.asarray(fit/est[:32].mean((0,1)),dtype='<f4')
    fixed=ranked(fit);selected=ranked(est[32:]*gain);ideal=ranked(true[32:])
    results=[]
    for sel in (fixed,selected,ideal):
        mask=np.ones(true[32:].shape,bool)
        np.put_along_axis(mask,np.broadcast_to(sel,(*mask.shape[:2],16)),False,axis=2)
        results.append((true[32:]*mask).sum(2).mean(1))
    return fixed,gain,selected,results


def audit(a):
    p=read(a.scores/'receipt.json')
    require([p[k] for k in ('method','model','demand','calibration','panel','summary','proof','lib','device')]
            ==['diagonal-v1',PACKAGE,DEMAND_TABLE,CAL_SHA,PANEL,SUMMARY,PROOF,PINS['generic'],'NVIDIA GeForce RTX 4090']
            and p['reference']['positions']==4096 and p['reference']['top1_matches']>=4092
            and p['reference']['max_abs']<=.002 and p['witness']==list(map(list,WITNESS))
            and set(p['layers'])==set(map(str,range(32))) and p['price']==prices(),'invalid source or packet bill')
    summary=[];deltas=[];upper=[];side=0;unions=[];maxerr=np.zeros(2)
    for i in range(32):
        def load(k,shape,dtype):
            path=bound(a.scores/str(i)/(k+'.npy'),p['layers'][str(i)][k])
            v=np.load(path,allow_pickle=False)
            require(v.shape==shape and v.dtype==dtype and np.isfinite(v).all(),'invalid '+k)
            return v
        energy=load('energy',(96,56,32),np.float32);pred=load('pred',energy.shape,np.float32)
        table=load('table',(32,14336),np.float16)
        require(table.min()>=0 and table.max()==1,'wrong table scaling')
        w8,w6=(load(k,(4,4096),np.float32).astype('d') for k in ('y8','y6'))
        x=load('x',(4,14336),np.float32).astype('d')
        checks=((np.square((w8-w6).reshape(4,32,128)).sum(-1),energy,2e-5,1e-12),
                (x**2@table.astype('d').T,pred,2e-4,1e-9))
        for j,(calculated,raw,rtol,atol) in enumerate(checks):
            observed=np.stack([raw[t,u] for t,u in WITNESS])
            np.testing.assert_allclose(calculated,observed,rtol=rtol,atol=atol)
            maxerr[j]=max(maxerr[j],float(np.max(np.abs(calculated-observed)/np.maximum(calculated,1e-30))))
        report=compare_rows(energy[:32],pred[:32],energy[32:],pred[32:],16)
        fixed,gain,sel,values=replay(energy,pred)
        require(fixed.tolist()==report['fixed_rows'] and gain.tolist()==report['gain']
                and sha256(sel.astype('<u4').tobytes()).hexdigest()==report['map_sha'],'ranking mismatch')
        for k,v in zip(('fixed','adaptive','oracle'),values,strict=True):
            np.testing.assert_allclose(v,report[k],rtol=0,atol=1e-14)
        union=union_four(sel,32);unions.append(union);side+=table.nbytes+gain.nbytes
        deltas.append(values[0]-values[1]);upper.append(values[0]-values[2])
        summary.append(dict(layer=i,fixed=float(values[0].mean()),adaptive=float(values[1].mean()),
                            oracle=float(values[2].mean()),fixed_rows=fixed.tolist(),map_sha=report['map_sha'],
                            changed=report['changed'],mean_union_four=float(union.mean())))
    decision=decide(deltas);u=np.stack(unions)
    totals={k:float(np.mean([s[k] for s in summary])) for k in ('fixed','adaptive','oracle','changed')}
    price=p['price'];summary_bill={k:[16*v,32*v] for k,v in price.items()}
    save(a.out,dict(source=sha256_file(a.scores/'receipt.json'),model=PACKAGE,rows=summary,means=totals,
         gate=decision,oracle_margin=float(np.mean(upper)),reference=p['reference'],device=p['device'],
         torch=p['torch'],cuda=p['cuda'],witness_max_rel=maxerr.tolist(),heldout_positions=64*56,
         grouped_decisions=int(u.size),mean_union_four=float(u.mean()),union_range=[int(u.min()),int(u.max())],
         single_token_selected_vs_all=summary_bill,sidecar_payload_bytes=side,
         independent_replay=True,windows=[float(x) for x in np.mean(deltas,axis=0)]))
    print(decision,totals,'four-token union',float(u.mean()),'sidecar bytes',side,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('scores','out'):p.add_argument(arg,type=Path)
    audit(p.parse_args())
