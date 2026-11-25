"""Engineering fixture: causal GPU feature drives real native packet requests, without labels."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from harpq.causal_prompt_policy import CausalPromptPolicy
from harpq.integrity import sha256_file
from harpq.mistral_mixed import stage_costs
from harpq.mistral_quality import RECEIPT_SHA
from harpq.mistral_signal import WARM,choose,prefix
from harpq.torch_projection import ProjectionSession
from mistral_mixed_inputs import device_settings
from run_mistral_pilot import build,read,save
from run_mistral_signal import input_ids,PROTOCOL


def run(root,pilot,lib,out,grouped=False):
    ids=input_ids(root,'gate')
    fit,g=[read(root/(phase+'.json')) for phase in ('fit','gate')]
    if (g['protocol']!=PROTOCOL or g['fit_sha256']!=sha256_file(root/'fit.json')
            or sha256_file(pilot/'full/receipt.json')!=RECEIPT_SHA):raise ValueError('wrong evidence')
    cost=stage_costs(read(pilot/'full/weights/manifest.json')['matrices'])[0]
    if cost!=(368,57941184,59310080):raise ValueError('incorrect packet geometry')
    features=np.asarray(g['feature']);cut=fit['fixture_cut']
    rows=[int(features.argmin()),int(features.argmax())]
    rule=dict(low='mid',high='stride',cut=cut,baseline='mid')
    if {choose(rule,features[j]) for j in rows}!={'mid','stride'}:raise ValueError('both branches not covered')
    length=17 if grouped else WARM+2
    device_settings();steps=[];summary=[];raw=np.empty((2,length,32000),dtype='f4')
    cache_bytes=256<<20
    with torch.inference_mode(),ProjectionSession(lib,pilot/'full/weights',cache_bytes,cache_bytes,
                                                 selective_base=True) as session,ExitStack() as hooks:
        net,state,order=build(pilot/'full',True,session,lib);trace=[]
        state.prefill=grouped
        for name in order:
            def visit(module,args,n=name):trace.append((n,state.prefix))
            hooks.callback(net.get_submodule(name).register_forward_pre_hook(visit).remove)
        controller=CausalPromptPolicy(rule)
        for i,j in enumerate(rows):
            controller.reset();kv=DynamicCache()
            t=0
            while t<length:
                width=controller.next_rows(length-t,(8,6)[i] if grouped else 1)
                state.names.clear();state.counts.clear();trace.clear();warm=bool(steps)
                if session.resident_bytes()!=((cache_bytes,cache_bytes) if warm else (0,0)):
                    raise ValueError('unexpected cache occupancy')
                # No input beyond this already-authorized precision span goes to the forward.
                with controller.step(net.model.layers,state,rows=width) as arm:
                    ret=net(input_ids=torch.tensor(ids[j:j+1,t:t+width],device='cuda'),past_key_values=kv,use_cache=True)
                kv=ret.past_key_values;c=dict(state.counts)
                expected='w4' if t<WARM else choose(rule,features[j])
                count=64+(8 if t>=WARM else 0)
                kvt=tuple(kv.key_cache)+tuple(kv.value_cache)
                if (arm!=expected or trace!=[(n,prefix(arm,n)) for n in order] or state.names!=order
                        or len(kvt)!=64 or any(v.shape!=(1,8,t+width,128) or v.dtype!=torch.float32 or
                                               not v.is_cuda for v in kvt) or
                        (c['requests'],c['chunks'],c['gpu_hits'],c['ram_hits'],c['ssd_physical'],
                         c['ssd_logical'],c['weight_h2d'],c['status_d2h'],c['gpu_evictions'],c['ram_evictions'])
                        !=(count*cost[0],count*cost[0],1024*warm,1024*warm,count*cost[2]-503316480*warm,
                           count*cost[1]-499163136*warm,count*cost[1]-267407360*warm,4*(224+count*cost[0]),0,0)):
                    raise ValueError('wrong live branch, packet counters or GPU KV')
                raw[i,t:t+width]=ret.logits[0].cpu().numpy();steps.append(dict(row=j,t=t,arm=arm,counts=c))
                if grouped:steps[-1]['width']=width
                t+=width
            if controller.feature_reads!=1 or not np.isclose(controller.feature,features[j],rtol=2e-4,atol=.002):
                raise ValueError('live feature differs from dense warm history')
            summary.append(dict(row=j,live=controller.feature,oracle=float(features[j]),arm=arm))
    # Gold arrays are consulted only after both native histories have finished.
    gold=[]
    for j,u in zip(rows,summary,strict=True):
        d=root/'gate'/u['arm'];r=read(d/'report.json')
        if (sha256_file(d/'report.json')!=g['rows'][u['arm']]['source_sha256'] or
                sha256_file(d/'logits.npy')!=r['logits']):raise ValueError('changed reference')
        gold.append(np.load(d/'logits.npy',mmap_mode='r',allow_pickle=False)[j,:length])
    gold=np.stack(gold);err=float(np.abs(raw-gold).max())
    if (not np.isfinite(raw).all() or not np.isfinite(gold).all() or not np.array_equal(
            raw.argmax(-1),gold.argmax(-1)) or not np.allclose(raw,gold,rtol=.002,atol=.002)):
        raise ValueError(f'causal native logits failed parity: {err}')
    out.mkdir(mode=0o700);np.save(out/'logits.npy',raw)
    save(out/'report.json',dict(kind='grouped_engineering_median' if grouped else 'engineering_median_not_learned',rule=rule,windows=summary,steps=steps,
         elements=int(raw.size),max_abs=err,library=sha256_file(lib),logits=sha256_file(out/'logits.npy'),
         gate_sha256=sha256_file(root/'gate.json')))
    print(summary,'max abs',err,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','pilot','library','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--grouped',action='store_true')
    a=p.parse_args();run(a.root,a.pilot,a.library,a.output,a.grouped)
