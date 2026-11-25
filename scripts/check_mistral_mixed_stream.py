"""Run a frozen mixed policy on real JIT packets and check both scores and weight traffic."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from harpq.integrity import sha256_file
from harpq.mistral_mixed import block_schedule,precision
from harpq.torch_projection import ProjectionSession
from mistral_mixed_inputs import load_ids,device_settings,policies
from run_mistral_pilot import build,read,save


def run(root,pilot,lib,arm):
    modes,cost=policies(root,pilot); selected=modes[arm]
    out=root/('native-'+arm);out.mkdir(mode=0o700)
    ids=torch.from_numpy(load_ids(root/'inputs','test')).cuda()
    device_settings()
    path=root/arm/'logits.npy';r=read(root/arm/'report.json')
    if (r['plan_sha256']!=sha256_file(root/'plan.json') or r['blocks']!=selected
            or r['logits_sha256']!=sha256_file(path)): raise ValueError('wrong oracle')
    gold=np.load(path,mmap_mode='r',allow_pickle=False)[[0,31],:4]
    raw,steps=stream_rows(pilot,lib,selected,cost,ids,gold)
    np.save(out/'logits.npy',raw)
    save(out/'report.json',dict(arm=arm,blocks=selected,plan_sha256=sha256_file(root/'plan.json'),
         logits_sha256=sha256_file(out/'logits.npy'),max_abs=float(np.abs(raw-gold).max()),steps=steps))
    print(arm,'native matched; max error',float(np.abs(raw-gold).max()),flush=True)


def stream_rows(pilot,lib,selected,cost,ids,gold):
    """Two independent four-position KV histories, one shared packet-cache session."""
    if tuple(ids.shape)!=(32,129) or gold.shape!=(2,4,32000) or gold.dtype!=np.float32:
        raise ValueError('wrong native spot-check coverage')
    raw=np.empty_like(gold); steps=[]
    extent_count,logical,phys=(c*(64+len(selected)) for c in cost)
    with torch.inference_mode(),ProjectionSession(lib,pilot/'full/weights',256<<20,256<<20,selective_base=True) as sess:
        net,state,order=build(pilot/'full',True,sess,lib)
        with block_schedule(net.model.layers,state,selected), ExitStack() as stack:
            trace=[]
            for name in order:
                def watch(module,args,n=name): trace.append((n,state.prefix))
                stack.callback(net.get_submodule(name).register_forward_pre_hook(watch).remove)
            expected=[(n,precision(n,selected)) for n in order]
            for row,window in enumerate((0,31)):
                cache=DynamicCache()
                for t in range(4):
                    trace.clear();state.names.clear();state.counts.clear()
                    ret=net(input_ids=ids[window:window+1,t:t+1],past_key_values=cache,use_cache=True)
                    cache=ret.past_key_values; kv=tuple(cache.key_cache)+tuple(cache.value_cache)
                    c=state.counts; warm=bool(steps)
                    if (trace!=expected or state.names!=order or len(kv)!=64
                        or any(v.shape!=(1,8,t+1,128) or not v.is_cuda or v.dtype!=torch.float32 for v in kv)
                        or (c['requests'],c['chunks'],c['gpu_hits'],c['ram_hits'],c['ssd_physical'],
                            c['ssd_logical'],c['weight_h2d'],c['status_d2h']) !=
                           (extent_count,extent_count,1024*warm,1024*warm,phys-503316480*warm,
                            logical-499163136*warm,logical-267407360*warm,4*(224+extent_count))):
                        raise ValueError(f'mixed path mismatch at window {window}, step {t}: {dict(c)}')
                    raw[row,t]=ret.logits.view(-1).cpu().numpy();steps.append(dict(c))
    if (not np.isfinite(raw).all() or not np.isfinite(gold).all() or
            not np.array_equal(raw.argmax(-1),gold.argmax(-1)) or not np.allclose(raw,gold,atol=.002,rtol=.002)):
        raise ValueError(f'mixed native parity failure; max_abs={np.abs(raw-gold).max()}')
    return raw,steps


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','pilot','library'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--arm',choices=('cal8','cal16'),required=True);a=p.parse_args()
    run(a.root,a.pilot,a.library,a.arm)
