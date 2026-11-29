"""CPU proof: decode actual W4 files and recompute every window's projection error."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from harpq.chunk_codec import reassemble_chunks
from harpq.chunk_container import ChunkedContainerReader
from harpq.dense_gram import cpu_window_mse,screen_gate,screen_decision
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_spec import SHARDS
from screen_mistral_gram import PANEL,GPU,LIB,check


def audit(model,run,panels):
    j=json.loads((run/'result.json').read_bytes())
    check(j['gpu']==GPU and j['library']==LIB and j['panels']==list(PANEL) and
          j['shards']=={f:list(v) for f,v in SHARDS.items()},'wrong identity')
    ids=[np.load(BytesIO(bound_bytes(p,h,65536)),allow_pickle=False)
         for p,h in zip(panels,PANEL,strict=True)]
    used=np.unique(np.concatenate([arr.ravel() for arr in ids]))
    train=np.random.default_rng(620298).choice(np.setdiff1d(np.arange(3,32000),used),4096,replace=False)
    check(not np.intersect1d(used,train).size and hashlib.sha256(train.astype('<i8').tobytes()).hexdigest()
          ==j['token_ids_sha'],'train overlap or identity')
    for f,(size,h) in SHARDS.items():
        check((model/f).stat().st_size==size and sha256_file(model/f)==h,'wrong checkpoint')
    records=[{'control':[],'candidate':[]} for _ in ids]; worst=0.
    with safe_open(model/next(iter(SHARDS)),framework='pt',device='cpu') as source:
        table=source.get_tensor('model.embed_tokens.weight')
        norm=source.get_tensor('model.layers.0.input_layernorm.weight').float().numpy()
        activations=[]
        for arr in ids:
            x=table[torch.from_numpy(arr)].float().numpy()
            activations.append((x / np.sqrt((x*x).mean(-1,keepdims=True)+np.float32(1e-5)))*norm)
        for tag in ('q_proj','k_proj','v_proj'):
            name='model.layers.0.self_attn.'+tag; control=None
            orig=source.get_tensor(name+'.weight').float().numpy()
            for mode in ('control','candidate'):
                rec=j['matrices'][tag][mode]; loc=run/(tag+'-'+mode)
                check({p.name:p.stat().st_size for p in loc.iterdir() if p.is_file()}==rec['sizes'],
                      'archived size ledger does not match disk')
                check(sha256_file(loc/'manifest.json')==rec['manifest'],'wrong pack')
                with ChunkedContainerReader(loc) as rd:
                    layout=rd.layout(name)
                    check(set(rd.layouts)=={name} and layout.stage_count==2,'wrong prefix family')
                    payload={(s,k):rd.read_chunk(name,s,k) for s in range(2) for k in range(layout.chunk_count)}
                    pair=reassemble_chunks(layout,payload,prefix=2)
                if control is not None:
                    check(control.payload_bytes==pair.payload_bytes and all(
                        np.array_equal(p.scales,q.scales) for p,q in zip(control.stages,pair.stages,strict=True))
                          and np.array_equal(control.stages[0].packed_codes,pair.stages[0].packed_codes),
                          'W2, scales or byte budget changed')
                else: control=pair
                # Independent: project the weight *error* once, not a difference of GPU outputs.
                err=orig-pair.dequantize(2)
                for i,x in enumerate(activations):
                    mse=cpu_window_mse(x,err)
                    other=np.asarray(rec['window_mse'][i])
                    np.testing.assert_allclose(mse,other,rtol=2e-4,atol=1e-12)
                    worst=max(worst,float(np.max(abs(mse-other)/mse)))
                    records[i][mode].append(mse)
    gates=[screen_gate(rec['control'],rec['candidate']) for rec in records]
    decision=screen_decision(j['matrices'],gates)
    check([t['passed'] for t in gates]==[t['passed'] for t in j['gates']] and
          decision==j['decision'] and decision['passed']==j['passed'],'decision did not reproduce')
    return dict(source=sha256_file(run/'result.json'),independent_gates=gates,
                window_mse_checked=2*3*(64+24),max_relative_mse_difference=worst)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','run','panel1','panel2','out'): p.add_argument(k,type=Path)
    a=p.parse_args(); report=audit(a.model,a.run,(a.panel1,a.panel2))
    with a.out.open('x') as f: json.dump(report,f,sort_keys=True,allow_nan=False)
    print(report,flush=True)
