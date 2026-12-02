"""Separate-label audit for the Mistral causal cold-group screen."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_ffn_floor import scope
from audit_w2_first import evaluate
from audit_w4_activation import array
from harpq.block_codec_fit import INPUT
from harpq.cold_up_groups import SKIPS,keep_for,bill,quality_gate,PROBES
from harpq.conditional_up import VBANK
from harpq.integrity import sha256_file
from harpq.refinement_regret import QUOTA
from harpq.w4_activation import FIT

STOCK='c2f5434d236e93ea52fee75d2e535ac13712f0bb8a0b712426375fcb88bdaea8'


def audit(folder,fit):
    ids=array(fit,FIT);r=json.loads((folder/'result.json').read_text());scope(r)
    keys={'base',*(f's{s}' for s in SKIPS)}
    if (r['inputs']!=INPUT or r['vbank']!=VBANK or r['pins']['base']!=r['pins']['s0'] or r['pins']['base']!=STOCK
            or set(r['pins'])!=set(r['routes']) or set(r['pins'])!=keys or sha256_file(folder/'witness.npz')!=r['witness']):
        raise ValueError('baseline, panel or source mismatch')
    loss={};energy={}
    with np.load(folder/'witness.npz',allow_pickle=False) as w:
        for s in SKIPS:
            k=f's{s}';loss[s]=evaluate(folder,k,r['pins'][k],ids,rows=32)[0];fractions=[]
            for i in range(32):
                n=f'model.layers.{i}.mlp.'
                if [r['routes'][k][n+x] for x in ('gate_proj','up_proj','down_proj')]!=['diag',list(QUOTA),'split-'+k]:
                    raise ValueError('changed optional count')
                for j in range(len(PROBES)):
                    tag=f'P{i}_{k}_{j}_';g=w[tag+'gate'].reshape(112,128);keep=keep_for(g,s)
                    mask=w[tag+'mask'];v=w[tag+'up'].reshape(112,128);base=w[tag+'base'].reshape(112,128)
                    power=np.square(g.astype('f8')).sum(1);paid=np.argsort(-power,kind='stable')[:20]
                    unpaid=mask.copy();unpaid[paid]=False
                    if (mask.dtype!=bool or np.flatnonzero(mask).tolist()!=keep or not mask[paid].all() or
                            np.count_nonzero(v[~mask]) or not np.array_equal(v[unpaid],base[unpaid])):
                        raise ValueError('mask ancestry or numerical witness')
                    fractions.append(float(power[~mask].sum()/power.sum()))
            energy[k]=float(np.mean(fractions))
    return dict(quality=quality_gate(loss),ppl={str(k):float(np.exp(v[:,16:].mean())) for k,v in loss.items()},
                estimate={str(s):{str(g):bill(s,g) for g in (2,4)} for s in SKIPS},probe_gate_energy_fraction=energy,
                stock=STOCK,receipt=sha256_file(folder/'result.json'),targets=1536)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('folder','fit','out'):p.add_argument(k,type=Path)
    a=p.parse_args();v=audit(a.folder,a.fit)
    with a.out.open('x') as f:json.dump(v,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
