"""Generate independent W4 histories with the existing eight-request packet stream; never time these as serial."""
import argparse
from pathlib import Path
import numpy as np
from budget_scope import save
from harpq.history_lookup import PANEL_ROWS,panel_summary
from harpq.integrity import sha256_file
from harpq.repaired_envelope import UPPER_IDS,PACKAGE,DEMAND_TABLE
from sustained_auth import LIBS


def run(a):
    import torch
    from harpq.request_cohort import generate_cohort
    from harpq.torch_projection import ProjectionSession
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build
    root=a.package
    if (a.out.exists() or sha256_file(root/'receipt.json')!=PACKAGE or sha256_file(a.ids)!=UPPER_IDS or
            sha256_file(a.library)!=LIBS['helper']):raise ValueError('changed evidence input or occupied output')
    ids=np.load(a.ids,allow_pickle=False)
    if ids.shape!=(64,65):raise ValueError('incorrect cohort source')
    prompts=ids[list(PANEL_ROWS),:16].tolist()
    device_settings();steps=[];stream=[[] for _ in prompts]
    with torch.inference_mode(),ProjectionSession(a.library,root/'weights',256<<20,256<<20,selective_base=True,
            compact_ram=True,reuse_stage_source=True,extent_reads=True,trusted_demand_sha256=DEMAND_TABLE) as session:
        net,state,order=build(root,True,session,a.library)
        if len(order)!=224 or net.config.eos_token_id!=2:raise ValueError('incorrect generator')
        state.prefill=True;state.prefix=2
        def observe(phase,members,pos,logits,cache):
            tensors=(*cache.key_cache,*cache.value_cache)
            if (len(tensors)!=64 or any(t.shape!=(len(members),8,pos,128) or t.device!=logits.device or
                    t.dtype!=torch.float32 for t in tensors) or state.counts.get('fallback_projections',0)):
                raise RuntimeError('invalid W4 history or KV layout')
            steps.append(dict(phase=phase,rows=[PANEL_ROWS[j] for j in members],position=pos,traffic=dict(state.counts)))
        def emit(j,t):stream[j].append(t)
        tokens=generate_cohort(net,state,order,prompts,width=8,prompt_rows=8,new_tokens=32,limit=256,
                               eos=2,emit=emit,observe=observe)
        if stream!=tokens:raise RuntimeError('emission mismatch')
    records={str(r):dict(prompt=p,tokens=t) for r,p,t in zip(PANEL_ROWS,prompts,tokens,strict=True)}
    return dict(records=records,summary=panel_summary(records),steps=steps,ids=UPPER_IDS,library=LIBS['helper'],
                package=PACKAGE,device=torch.cuda.get_device_name(),torch=torch.__version__,width=8)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('package','library','ids','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();save(a.out,run(a))
