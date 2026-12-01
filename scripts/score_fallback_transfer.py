"""Evaluate one predeclared half of PROMPT_DEV with the frozen missing-tail correction."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
import torch
from anchor_device import attach_shared
from budget_scope import cgroup,save
from harpq import mixtral_wsl as wsl,qlang
from harpq.down_fallback import unwire
from harpq.lazy_experts import bound_bytes
from harpq.mistral_mixed import TRAIN_SHA
from harpq.mlp_leaf_trade import separate,DEV_SEAL
from harpq.physical_cohort import PROMPT_DEV
from qualify_down_fallback import TABLE,GATE,GPU
from score_down_fallback import corrected_engine
from score_mlp_leaf_trade import Trade,forward,read


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    if not read(a.gate,GATE)['advance']:raise ValueError('unqualified candidate')
    dev=read(a.dev,DEV_SEAL);fit=read(a.fit,qlang.SEAL)['panels']['fit']
    if (dev['panel'],dev['source'],len(dev['starts']),fit['file'],fit['source'],len(fit['starts']))!=(
        PROMPT_DEV,TRAIN_SHA,64,qlang.PINS['fit'],TRAIN_SHA,32):raise ValueError('panel identity')
    separate(dev['starts'],fit['starts'])
    raw=np.load(BytesIO(bound_bytes(a.panel,PROMPT_DEV,65536)),allow_pickle=False)
    if raw.shape!=(64,65) or raw.dtype!=np.int64 or raw.min()<0 or raw.max()>=32000:raise ValueError('IDs')
    ids=raw[a.half*32:(a.half+1)*32];a.arm='center'
    factory=Trade if a.mode=='ordinary' else corrected_engine(unwire(bound_bytes(a.table,TABLE,4096)),False)
    v,e=forward(a,ids,cg,idle,factory,attach=attach_shared);changes=getattr(e,'checked',{})
    if len(changes)!=(32 if a.mode=='learned' else 0):raise ValueError('incomplete correction')
    save(a.out/'result.json',dict(**v,mode=a.mode,half=a.half,panel=PROMPT_DEV,fit=qlang.SEAL,dev=DEV_SEAL,
        ids=sha256(ids.tobytes()).hexdigest(),table=TABLE if a.mode=='learned' else None,changes=changes))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('ordinary','learned'))
    p.add_argument('half',type=int,choices=(0,1))
    for k in ('panel','dev','fit','model','packs','mc1','maps','crc','gate','table','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
