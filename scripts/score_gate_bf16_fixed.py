"""Checkpoint-gate intervention at the frozen original W6 up-band tape (quality only)."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from harpq import mixtral_wsl as wsl
from harpq.down_generation import PACK
from harpq.gate_route_cross import ROSTER, RouteTape
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_scale import GATES
from harpq.mistral_spec import SHARDS
from qgroup_study import GPU, write
from score_gate_table_dev import worker
from score_mistral_cells import score


def run(a):
    if a.arm!='original':raise ValueError('headroom uses only the original W6 control')
    a.pin=None
    for k,v in dict(mode='cells',role='down',cellpin=PACK,phase_policy='micro',external=None,
                    selector_check=None,route_source=None,external_targets=False).items():setattr(a,k,v)
    roster=json.loads(bound_bytes(a.roster,ROSTER,8192))
    hook=RouteTape(a.tapes,roster['original'],False);w6={};extra={};owners={}
    for fname,(size,pin) in SHARDS.items():
        path=a.model/fname
        if path.stat().st_size!=size or sha256_file(path)!=pin:raise ValueError('checkpoint identity')
        with safe_open(path,framework='pt',device='cpu') as sf:
            for n in GATES:
                if n+'.weight' in sf.keys():
                    if n in owners:raise ValueError('duplicate gate')
                    owners[n]=fname
    if set(owners)!=GATES:raise ValueError('missing BF16 gate')

    class Exact(worker(a,w6,hook)):
        def linear(self,n,x,arm):
            # This ordinary computation is a measured numerical control, not
            # a BF16 file bill. Its result is never returned for a gate.
            old=super().linear(n,x,arm)
            if n not in GATES:return old
            if n in extra:raise ValueError('duplicate intervention')
            w=x.new_empty((14336,4096));fname=owners[n]
            with safe_open(a.model/fname,framework='pt',device='cpu') as sf:
                src=sf.get_slice(n+'.weight')
                if src.get_dtype()!='BF16' or src.get_shape()!=[14336,4096]:raise ValueError('gate type/shape')
                for r in range(0,14336,128):w[r:r+128].copy_(src[r:r+128].float())
            y=torch.nn.functional.linear(x,w)
            self.gate=(int(n.split('.')[2]),torch.nn.functional.silu(y))
            stats={}
            for k,s in [('prefill',slice(0,16)),('suffix',slice(16,64))]:
                energy=err=0.
                for j in range(0,len(y),4):
                    target=y[j:j+4,s].double()
                    energy+=float(target.square().sum())
                    err+=float((old[j:j+4,s].double()-target).square().sum())
                if not 0<err<float('inf') or not 0<energy<float('inf'):raise ValueError('invalid matched-input error')
                stats[k]=[err,energy]
            extra[n]=dict(source=fname,bf16_tensor_bytes=w.numel()*2,stats=stats)
            return y

    with wsl.gpu_lock(GPU):score(a,Exact)
    if (hook.count!=32 or set(extra)!=GATES or set(w6)!=GATES or
        any(z!=[46333952,44957696,0] for z in w6.values())):raise ValueError('incomplete intervention')
    write(a.out/'admission.json',dict(kind='bf16-gates-fixed-original',raw=sha256_file(a.out/'result.json'),
        original_tape=ROSTER,shards=SHARDS,projection_stats=extra,w6_gates=w6,
        extra_bf16_tensor_bytes=sum(v['bf16_tensor_bytes'] for v in extra.values())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('arm',choices=('original',))
    for k in ('panel','model','packs','crc','maps','cellroot','out'):p.add_argument(k,type=Path)
    p.add_argument('--tapes',required=True,type=Path);p.add_argument('--roster',required=True,type=Path)
    run(p.parse_args())
