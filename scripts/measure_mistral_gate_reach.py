"""Offline CPU diagnostic: no panel, logits, CUDA or new pack."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from budget_scope import cgroup
from harpq.anchor_packets import read_matrix
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_history import FIT,catalog
from harpq.mistral_gate_reach import measure
from harpq.mistral_gate_scale import GATES
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from qgroup_study import CRC,MANIFEST,write


def run(model,pack,crc,out):
    group=cgroup(4);torch.set_num_threads(1)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or sha256_file(crc)!=CRC:raise ValueError('CPU-only pinned reader')
    mats=catalog(pack/'manifest.json',MANIFEST);checksum=native_checksum(crc)
    stats_pin='b08a7063099a2331b99dc765f68c598984f50975cc57865798d26b1d0224ed43'
    old=json.loads(bound_bytes(pack/'weights.json',stats_pin,32768));results={}
    for file,(size,pin) in SHARDS.items():
        path=model/file
        if path.stat().st_size!=size or sha256_file(path)!=pin:raise ValueError('wrong BF16 source')
        with safe_open(path,framework='pt',device='cpu') as z:
            for name in sorted(GATES):
                key=name+'.weight'
                if key not in z.keys():continue
                t=z.get_slice(key);meta=mats[name];total=None;n=0
                if t.get_dtype()!='BF16' or list(t.get_shape())!=meta['shape'] or name in results:
                    raise ValueError('unexpected matrix inventory')
                for row,parts,_ in read_matrix(pack,name,meta,4,checksum):
                    if row!=n//meta['shape'][1]:raise ValueError('stripe order')
                    weight=t[row:row+128].float().numpy()
                    v=measure(weight,parts)
                    if total is None:total={k:np.array(x) for k,x in v.items()}
                    else:
                        for k,x in v.items():total[k]+=x
                    n+=weight.size
                if (n!=14336*4096 or n!=old[name]['weights'] or not np.allclose(
                    total['actual_sse'],old[name]['candidate_sse'][2:],rtol=1e-11,atol=0)
                    or np.any(total['oracle_sse']>total['actual_sse']*(1+1e-11))
                    or np.any(total['range_sse']>total['oracle_sse']*(1+1e-11))):raise ValueError('SSE control')
                results[name]=dict(weights=n,original_sse=old[name]['original_sse'][2:],
                                   **{k:v.tolist() for k,v in total.items()})
                print('verified matrix',len(results),flush=True)
    if set(results)!=GATES:raise ValueError('missing gate')
    sums={k:np.sum([m[k] for m in results.values()],axis=0).tolist() for k in next(iter(results.values()))}
    write(out,dict(pack=FIT,stats=stats_pin,scope=group.name,totals=sums,matrices=results))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','pack','crc','out'):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
