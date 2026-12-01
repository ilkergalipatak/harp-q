"""Generate from the registered prompt using reconstructed dense projections and an independent GPU KV."""
import sys
import time
import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from harpq.micro_wire import OwnStream
from qcompact_oracle import GPU,MANIFEST,MAP,PROBE,save,write


def rolling(a,e,net,state,order,idle,idx):
    if not a.own_wire or a.wiki.exists() or a.play.exists():raise ValueError("prompt-only scope required")
    wire=OwnStream(sys.stdin.read(2048),lambda *args:print(*args,time.monotonic_ns(),flush=True))
    if wire.horizon!=16:raise ValueError("registered horizon is sixteen")
    if getattr(a,'free_rank_witness',False):
        from micro_selector_capture import Capture
        e.witness=Capture('free-play',31)
    cache=DynamicCache();scores=[];choices=[];calls=[];emitted=[]
    wire.ready()
    while wire.pos<len(wire.inputs):
        start=wire.pos;ids=wire.inputs[start:].copy();width=len(ids)
        if getattr(e,'witness',None):e.witness_start=start
        if width!=(1 if start else 16):raise ValueError("wrong causal schedule")
        state.names.clear();e.capture.clear();before=e.read
        y=net(input_ids=torch.tensor([ids],device='cuda'),past_key_values=cache,use_cache=True)
        kv=(*cache.key_cache,*cache.value_cache);end=start+width
        file_bytes=e.read-before
        if (state.names!=order or len(order)!=224 or e.gate is not None or len(e.capture)!=32 or
            y.logits.shape!=(1,width,32000) or y.past_key_values is not cache or len(kv)!=64 or
            any(not v.is_cuda or v.shape!=(1,8,end,128) for v in kv) or
            file_bytes!=sum(sum(idx[n]['size'][:e.depths[n]]) for n in order)):
            raise ValueError("incomplete dense graph, KV or file accounting")
        z=y.logits[0].cpu().numpy().copy()
        c=np.stack([e.capture[i][0] for i in range(32)],axis=1)
        if c.shape!=(width,32,472):raise ValueError("missing actual selections")
        for pos,(token,pred) in enumerate(zip(ids,z.argmax(1).tolist(),strict=True),start):
            wire.accept(pos,token,pred)
            if pos>=15:emitted.append(pred)
        scores.extend(z);choices.extend(c);calls.append([width,end,file_bytes])
    pin=save(a.out,'own',scores,choices)
    result=dict(gpu=GPU,idle=idle,manifest=MANIFEST,map=MAP,probe=PROBE,
                archive=pin,inputs=wire.inputs,emitted=emitted,rolling_calls=calls)
    if getattr(e,'witness',None):result['selector']=e.witness.save(a.out)
    write(a.out/'result.json',result)
