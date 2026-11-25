"""Observe actual per-projection prefix and transfers in a capped 64-position native Mistral prefill."""
import sys
import time
from pathlib import Path
from budget_scope import witness,read_bytes,save


def run():
    root,lib,out=map(Path,sys.argv[1:4]);arm=sys.argv[4];probe=witness()
    import numpy as np
    import torch
    from transformers.cache_utils import DynamicCache
    from audit_compact_budget import read,bound,require
    from audit_memory_envelope import packet_plan
    from harpq.integrity import sha256_file
    from harpq.kv_shift import prefix,allowance
    from harpq.mistral_quality import RECEIPT_SHA
    from harpq.streamed_tinyllama import PacketLinear
    from harpq.torch_projection import ProjectionSession
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build

    ids=list(map(int,sys.stdin.read().split()))
    require(len(ids)==64 and min(ids)>=0 and max(ids)<32000,'expected 64 teacher-forced input positions')
    r=read(bound(root/'receipt.json',RECEIPT_SHA));cat=read(bound(root/'weights/manifest.json',r['manifest_sha256']))
    subset=[m for m in cat['matrices'] if m['id'].endswith(('.k_proj','.v_proj'))]
    kv_cost=packet_plan({'matrices':subset},0,0,False,False,projections=64,stages=1)[0]['ssd_physical']

    class Observed(PacketLinear):
        def forward(self,x):
            s=self.owner;s.prefix=prefix(arm,self.name,s.group)
            metrics=('requests','ssd_physical','weight_h2d','gpu_hits','ram_hits')
            before=[s.counts[k] for k in metrics]
            y=super().forward(x)
            s.records.append([self.name,s.prefix,*[s.counts[k]-v for k,v in zip(metrics,before,strict=True)]])
            return y

    device_settings()
    with torch.inference_mode(),ProjectionSession(lib,root/'weights',256<<20,1280<<20,selective_base=True,
            compact_ram=True,reuse_stage_source=True,extent_reads='--extent-reads' in sys.argv[5:]) as session:
        net,s,order=build(root,True,session,lib);s.prefill=True
        for name in order:
            parent,key=name.rsplit('.',1);m=net.get_submodule(name)
            setattr(net.get_submodule(parent),key,Observed(name,m.rows,m.cols,s))
        require(session.resident_bytes()==(0,0),'unexpected warm initial state')
        x=torch.tensor([ids],device='cuda');cache=DynamicCache();steps=[];logits=[]
        for g in range(8):
            s.group=g;s.records=[];s.counts.clear();s.names.clear()
            quotes=session.aligned_read_quotes();charge=allowance(arm,g,quotes,kv_cost,4<<30)
            session.begin_read_limit(charge);before=read_bytes();start=time.monotonic_ns()
            try:
                y=net(input_ids=x[:,g*8:(g+1)*8],past_key_values=cache,use_cache=True)
                torch.cuda.synchronize()
            finally:
                used=session.end_read_limit()
            end=time.monotonic_ns();block=read_bytes()-before
            require(s.names==order and len(s.records)==224 and y.past_key_values is cache and
                    not s.counts.get('fallback_projections') and block==charge==used==s.counts['ssd_physical'],
                    'incomplete native traverse, fallback or incorrect physical charge')
            kv=tuple(cache.key_cache)+tuple(cache.value_cache)
            require(len(kv)==64 and all(t.is_cuda and t.dtype==torch.float32 and
                    t.shape==(1,8,8*(g+1),128) for t in kv),'incomplete CUDA KV')
            steps.append(dict(group=g,quotes=quotes,charged=used,block=block,counts=dict(s.counts),
                         records=s.records,kv=sum(t.nbytes for t in kv),ns=end-start))
            logits.append(y.logits[0]);print(g,used,block,flush=True)
        path=out/'logits.npy';np.save(path,torch.cat(logits).cpu().numpy(),allow_pickle=False)
        save(out/'native.json',dict(probe=probe,ids=ids,arm=arm,steps=steps,occupied=session.resident_bytes(),
             receipt=RECEIPT_SHA,lib=sha256_file(lib),logits=sha256_file(path),device=torch.cuda.get_device_name()))


if __name__=='__main__':run()
