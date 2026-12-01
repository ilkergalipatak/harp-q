"""Independent qswap fit replay with the untouched pre-intervention Trade implementation."""
import argparse
from importlib.util import module_from_spec,spec_from_file_location
from io import BytesIO
from pathlib import Path
import numpy as np
import torch
from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.qswap import PINS,SEAL
from qgroup_study import GPU,write
from score_mlp_leaf_trade import forward,read

ORIGINAL='20ee33169444c29ebf147bf86010c9b971d7c54fafa2fbbd497b8435590d4342'


@torch.inference_mode()
def replay(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    if sha256_file(a.legacy)!=ORIGINAL or read(a.seal,SEAL)['panels']['fit']['file']!=PINS['fit']:
        raise ValueError('wrong legacy scorer or fit')
    spec=spec_from_file_location('pinned_leaf_trade',a.legacy)
    old=module_from_spec(spec);spec.loader.exec_module(old)
    a.arm='center'
    ids=np.load(BytesIO(bound_bytes(a.panel,PINS['fit'],65536)),allow_pickle=False)
    v,_=forward(a,ids,cg,idle,old.Trade)
    # Do not use the instrumented worker's values as inputs to this forward.
    ref=read(a.control,a.pin)
    for k in ('arm','map','original','mc1','gpu','calls','model_stage_bytes','routes','target_losses','boot'):
        if ref[k]!=v[k]:raise ValueError('control changed: '+k)
    if v['scope']==ref['scope'] or ref['policy']!='energy' or ref['panel']!=PINS['fit']:
        raise ValueError('wrong compared control')
    write(a.out/'verified.json',dict(legacy=ORIGINAL,control=a.pin,scope=v['scope'],idle=idle,
        model_stage_bytes=v['model_stage_bytes'],targets=ids.shape[0]*(ids.shape[1]-1),
        rank_records=len(v['routes']),exact=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('legacy','panel','seal','model','packs','crc','maps','mc1','control','out'):p.add_argument(n,type=Path)
    p.add_argument('pin');a=p.parse_args()
    with wsl.gpu_lock(GPU):replay(a)
