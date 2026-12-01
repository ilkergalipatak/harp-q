"""Freeze two host layouts using only sealed development B, before evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_granite_native_cache import SLOTS
from audit_granite_selected import data
from audit_marian_bands import read,require
from freeze_granite_rtn_slots import TRAIN
from harpq.granite_global_residency import fit,hit_counts,layout_steps
from harpq.granite_prompt_slots import _tiers
from harpq.granite_rtn_placement import ordering


def freeze(train,ranks):
    r=read(train/'result.json',TRAIN);order=read(ranks,SLOTS)['frequency']
    with data(train/'witness.npz',r['witness']) as f:x=f['ordered'].reshape(64,64,24,8)
    require(np.array_equal(ordering(x),order),'different training routes or ranking')
    p,s=hit_counts(x);maps={}
    for b,width in [('tight',1),('wide',2)]:
        gpu=_tiers(order,width).copy();gpu[gpu==2]=0;none=np.zeros_like(gpu,dtype=bool)
        baseline=sum(layout_steps(y,gpu,none)[16:,1].sum() for y in x)
        for kind in ('prefix','joint'):
            d,t,gain,used=fit(p,s,order,width,kind=='joint')
            observed=sum(layout_steps(y,d,t)[16:,1].sum() for y in x)
            require(gain==baseline-observed and used<=24*2*width*1277952,'training objective differs from execution')
            maps[b+'/'+kind]=dict(dest=d.tobytes().hex(),tails=t.tobytes().hex(),gain=gain,charged=used,
                host_slots_by_layer=np.sum(d==2,axis=1).tolist(),tail_slots_by_layer=t.sum(axis=1).tolist())
    return dict(train=TRAIN,witness=r['witness'],ranks=SLOTS,maps=maps)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('train','ranks'):p.add_argument(k,type=Path)
    print(json.dumps(freeze(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
