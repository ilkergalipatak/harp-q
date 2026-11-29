"""Secondary static-RTN quality context for an already independently audited W4 screen."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from harpq.dense_gram import cpu_window_mse
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_spec import SHARDS
from harpq.model_pilot import rtn4
from screen_mistral_gram import PANEL,check


def measure(a):
    proof=json.loads(a.audit.read_bytes())
    run=json.loads(bound_bytes(a.run/'result.json',proof['source'],1<<20))
    check(proof['window_mse_checked']==528 and run['panels']==list(PANEL),'wrong screened panel')
    ids=[np.load(BytesIO(bound_bytes(p,h,65536)),allow_pickle=False)
         for p,h in zip((a.first,a.second),PANEL,strict=True)]
    filename=next(iter(SHARDS)); size,h=SHARDS[filename]
    check((a.model/filename).stat().st_size==size and sha256_file(a.model/filename)==h,'wrong weights')
    results={}
    with safe_open(a.model/filename,framework='pt',device='cpu') as source:
        table=source.get_tensor('model.embed_tokens.weight')
        norm=source.get_tensor('model.layers.0.input_layernorm.weight').float().numpy()
        xs=[]
        for t in ids:
            x=table[torch.from_numpy(t)].float().numpy()
            xs.append(x/np.sqrt((x*x).mean(-1,keepdims=True)+np.float32(1e-5))*norm)
        for tag in ('q_proj','k_proj','v_proj'):
            w=source.get_tensor('model.layers.0.self_attn.'+tag+'.weight').float().numpy()
            approx,nbytes=rtn4(w,128)
            windows=[cpu_window_mse(x,w-approx) for x in xs]
            check(all(np.isfinite(v).all() and v.min()>0 for v in windows),'bad RTN reference')
            ratios={m:[float(np.mean(v)/rt.mean()) for v,rt in zip(
                    run['matrices'][tag][m]['window_mse'],windows,strict=True)]
                    for m in ('candidate','control')}
            results[tag]=dict(rtn_windows=[w.tolist() for w in windows],payload_estimate=nbytes,
                              harp_over_rtn=ratios)
    return dict(run=proof['source'],audit=sha256_file(a.audit),matrices=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','run','audit','first','second','out'): p.add_argument(k,type=Path)
    a=p.parse_args(); result=measure(a)
    with a.out.open('x') as f: json.dump(result,f,sort_keys=True,allow_nan=False)
